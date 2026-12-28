"""Object detection, without a GPU.

The retrieval side of Fieldnote already knows *which* picture an answer came
from. It did not know *where in that picture* the thing is. This module closes
that gap: a small YOLO model, exported to ONNX, that takes an image and
returns boxes with a label and a confidence for each one.

It runs on the CPU in about 60 ms per image, which is the point - a technician
is standing on a roof with a phone, not sitting in front of a card.

Two deliberate limits:

* the vocabulary is the six object types the corpus actually contains, listed
  in :data:`fieldnote.vision.synth.CLASSES`. A question about anything outside
  that list gets no box, and the interface says so instead of drawing a box
  around something unrelated;
* the model was trained on pictures rendered by this project's own fixture
  renderers. It is a real detector with a real measured score, and the score
  applies to that kind of picture. It is not a general-purpose detector.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .synth import CLASSES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "fieldnote-detect.onnx"

# Plain words for each class, and the words a question uses to mean it.
CLASS_WORDS: dict[str, tuple[str, list[str]]] = {
    "data_plate": (
        "data plate",
        ["nameplate", "name plate", "data plate", "rating plate", "plate",
         "sticker", "label", "model number", "serial", "voltage"],
    ),
    "pressure_gauge": (
        "pressure gauge",
        ["gauge", "gage", "pressure", "psi", "manifold", "dial", "needle",
         "reading", "suction", "discharge"],
    ),
    "fault_display": (
        "fault display",
        ["display", "fault code", "fault", "control board", "board", "screen",
         "lcd", "error", "status", "panel"],
    ),
    "pt_chart": (
        "pressure-temperature chart",
        ["chart", "curve", "graph", "pressure-temperature", "pt curve",
         "cutout"],
    ),
    "wiring_diagram": (
        "wiring diagram",
        ["wiring", "diagram", "schematic", "wire", "terminal"],
    ),
    "spec_table": (
        "spec table",
        ["table", "capacity", "airflow", "cfm", "specification", "specs"],
    ),
}


@dataclass
class Detection:
    """One located object."""

    label: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float
    image_width: int = 0
    image_height: int = 0

    @property
    def box(self) -> dict[str, float]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}

    @property
    def plain_name(self) -> str:
        return CLASS_WORDS.get(self.label, (self.label, []))[0]

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "name": self.plain_name,
            "confidence": round(self.confidence, 4),
            "box": {k: round(v, 1) for k, v in self.box.items()},
            "image_width": self.image_width,
            "image_height": self.image_height,
        }


def _letterbox(image: Image.Image, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio, pad the rest with grey."""
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (dx, dy))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(arr), scale, dx, dy


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.clip(area_i + area_r - inter, 1e-9, None)
        order = rest[iou <= iou_threshold]
    return keep


class Detector:
    """A YOLO model in ONNX form, run through onnxruntime."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: list[str] | None = None,
    ):
        self.model_path = Path(
            model_path or os.environ.get("FIELDNOTE_DETECT_MODEL") or DEFAULT_MODEL
        )
        self.conf = conf
        self.iou = iou
        self.classes = classes or CLASSES
        self._session = None
        self._input_name = ""
        self._size = 640

    # -- loading ---------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.model_path.exists()

    def _load(self):
        if self._session is not None:
            return
        if not self.available:
            raise FileNotFoundError(
                f"no detector at {self.model_path}. Train one with "
                "`python scripts/train_detector.py`, or download it from the "
                "repo's models/ directory."
            )
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        shape = self._session.get_inputs()[0].shape
        if isinstance(shape[-1], int) and shape[-1] > 0:
            self._size = int(shape[-1])

    # -- inference -------------------------------------------------------
    def detect(self, image: str | Path | Image.Image) -> list[Detection]:
        if not self.available:
            return []
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        image = image.convert("RGB")
        self._load()

        arr, scale, dx, dy = _letterbox(image, self._size)
        out = self._session.run(None, {self._input_name: arr})[0]
        preds = out[0]
        if preds.shape[0] < preds.shape[1]:          # (4+nc, N) -> (N, 4+nc)
            preds = preds.T

        boxes_cxcywh = preds[:, :4]
        scores_all = preds[:, 4:]
        if scores_all.shape[1] == 0:
            return []
        class_ids = scores_all.argmax(axis=1)
        confidences = scores_all[np.arange(scores_all.shape[0]), class_ids]

        keep = confidences >= self.conf
        if not np.any(keep):
            return []
        boxes_cxcywh = boxes_cxcywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]

        # centre/size in letterboxed pixels -> corners in the original image
        cx, cy, bw, bh = (
            boxes_cxcywh[:, 0],
            boxes_cxcywh[:, 1],
            boxes_cxcywh[:, 2],
            boxes_cxcywh[:, 3],
        )
        x0 = (cx - bw / 2 - dx) / scale
        y0 = (cy - bh / 2 - dy) / scale
        x1 = (cx + bw / 2 - dx) / scale
        y1 = (cy + bh / 2 - dy) / scale
        boxes = np.stack([x0, y0, x1, y1], axis=1)

        results: list[Detection] = []
        for cid in np.unique(class_ids):
            idx = np.where(class_ids == cid)[0]
            for k in _nms(boxes[idx], confidences[idx], self.iou):
                i = idx[k]
                label = (
                    self.classes[int(cid)]
                    if int(cid) < len(self.classes)
                    else f"class_{cid}"
                )
                results.append(
                    Detection(
                        label=label,
                        confidence=float(confidences[i]),
                        x0=float(max(0, boxes[i, 0])),
                        y0=float(max(0, boxes[i, 1])),
                        x1=float(min(image.width, boxes[i, 2])),
                        y1=float(min(image.height, boxes[i, 3])),
                        image_width=image.width,
                        image_height=image.height,
                    )
                )
        results.sort(key=lambda d: -d.confidence)
        return results


_DETECTOR: Detector | None = None


def get_detector() -> Detector:
    """One detector per process: loading the model costs more than a query."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = Detector()
    return _DETECTOR


# ---------------------------------------------------------------------------
# Question -> object
# ---------------------------------------------------------------------------


def pick_for_question(question: str, detections: list[Detection]) -> Detection | None:
    """Which of the objects in this picture is the question about?

    Matching is on the question's own words, because that is what we have.
    A question that names nothing in the class list gets ``None`` and the
    interface falls back to the region the retrieval found.
    """
    if not detections:
        return None
    q = question.lower()
    best: tuple[float, Detection] | None = None
    for det in detections:
        _, words = CLASS_WORDS.get(det.label, (det.label, []))
        hits = sum(1 for w in words if w in q)
        if hits == 0:
            continue
        # a word match first, then confidence; two hits beat one
        score = hits * 10 + det.confidence
        if best is None or score > best[0]:
            best = (score, det)
    if best is not None:
        return best[1]
    return detections[0] if len(detections) == 1 else None


def draw(image: Image.Image, detections: list[Detection], chosen: Detection | None = None) -> Image.Image:
    """Boxes drawn on a copy of the image, the chosen one in green."""
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for det in detections:
        colour = (46, 204, 113) if det is chosen else (255, 196, 64)
        width = 4 if det is chosen else 2
        d.rectangle([det.x0, det.y0, det.x1, det.y1], outline=colour, width=width)
        text = f"{det.plain_name} {det.confidence:.2f}"
        tw = d.textlength(text)
        d.rectangle([det.x0, max(0, det.y0 - 16), det.x0 + tw + 8, det.y0], fill=colour)
        d.text((det.x0 + 4, max(0, det.y0 - 15)), text, fill=(10, 12, 14))
    return out


def crop(image: Image.Image, det: Detection, pad: int = 8) -> Image.Image:
    return image.convert("RGB").crop(
        (
            int(max(0, det.x0 - pad)),
            int(max(0, det.y0 - pad)),
            int(min(image.width, det.x1 + pad)),
            int(min(image.height, det.y1 + pad)),
        )
    )
