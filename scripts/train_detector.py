"""Train the object detector and write its score.

Run this where there is at least a couple of gigabytes of RAM and a CPU:
GitHub Actions does it on every change to the detector, and the resulting
``models/fieldnote-detect.onnx`` is committed so nobody has to train it to use
it.

    python scripts/train_detector.py --epochs 40

What it writes:

* ``models/fieldnote-detect.onnx`` - the model the app loads
* ``data/artifacts/detection_report.json`` - every number, machine readable
* ``data/artifacts/detection_report.md`` - the same numbers as a table

The evaluation is on pictures the model never saw: the generator is seeded, and
the held-out set uses a different seed range from the training set.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Running `python scripts/train_detector.py` puts scripts/ on the path, not the
# repository root, so the package would not be importable on a fresh checkout.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Where each object sits in the corpus photos, in the photo's own pixels.
# These come from the renderer that draws them, not from a mouse.
CORPUS_CHECK = [
    ("job_photo_nameplate.png", "data_plate", (238, 288, 962, 652), "render_photo_nameplate"),
    ("job_photo_suction_gauge.png", "pressure_gauge", (150, 120, 850, 820), "render_photo_gauge"),
    ("job_photo_control_board.png", "fault_display", (110, 110, 890, 660), "render_photo_fault_display"),
]


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/fieldnote-det")
    ap.add_argument("--train", type=int, default=480)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--out", default=str(ROOT / "models" / "fieldnote-detect.onnx"))
    args = ap.parse_args()

    from fieldnote.vision.synth import CLASSES, write_dataset

    work = Path(args.work)
    data_dir = work / "dataset"
    t0 = time.time()
    info = write_dataset(data_dir, train=args.train, val=args.val, seed=args.seed)
    print(f"[detector] wrote {info['images']} pictures in {time.time() - t0:.0f}s")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data_dir / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        workers=2,
        seed=args.seed,
        deterministic=True,
        project=str(work / "runs"),
        name="fieldnote",
        exist_ok=True,
        plots=False,
        val=True,
        patience=max(10, args.epochs // 3),
        verbose=True,
    )

    best = work / "runs" / "fieldnote" / "weights" / "best.pt"
    model = YOLO(str(best))
    metrics = model.val(data=str(data_dir / "data.yaml"), split="val", device="cpu",
                        project=str(work / "runs"), name="val", exist_ok=True, plots=False)

    per_class = {}
    names = metrics.names
    for i, idx in enumerate(metrics.box.ap_class_index):
        name = names[int(idx)]
        per_class[name] = {
            "precision": float(metrics.box.p[i]),
            "recall": float(metrics.box.r[i]),
            "map50": float(metrics.box.ap50[i]),
            "map50_95": float(metrics.box.ap[i]),
        }

    exported = model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=False)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, out_path)

    # ---- the same three pictures the retrieval corpus uses ---------------
    from fieldnote.fixtures.render import (
        render_photo_fault_display,
        render_photo_gauge,
        render_photo_nameplate,
    )
    from fieldnote.vision.detect import Detector

    detector = Detector(out_path, conf=0.25)
    renderers = {
        "render_photo_nameplate": lambda: render_photo_nameplate({}),
        "render_photo_gauge": lambda: render_photo_gauge({}),
        "render_photo_fault_display": lambda: render_photo_fault_display({}),
    }
    corpus_check = []
    for filename, cls, rect, renderer in CORPUS_CHECK:
        image = renderers[renderer]()
        found = [d for d in detector.detect(image) if d.label == cls]
        best_hit = max(found, key=lambda d: d.confidence) if found else None
        corpus_check.append(
            {
                "photo": filename,
                "expected": cls,
                "detected": bool(best_hit),
                "confidence": round(best_hit.confidence, 3) if best_hit else 0.0,
                "iou": round(_iou((best_hit.x0, best_hit.y0, best_hit.x1, best_hit.y1), rect), 3)
                if best_hit
                else 0.0,
            }
        )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "classes": CLASSES,
        "train_images": info["images"]["train"],
        "val_images": info["images"]["val"],
        "train_objects": sum(info["objects"].values()),
        "objects_per_class": info["objects"],
        "overall": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        },
        "per_class": per_class,
        "corpus_photos": corpus_check,
        "onnx_bytes": out_path.stat().st_size,
    }
    artifacts = ROOT / "data" / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "detection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (artifacts / "detection_report.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    return 0


def _markdown(r: dict) -> str:
    o = r["overall"]
    lines = [
        "# Detector report",
        "",
        f"Model: `{r['model']}`, {r['epochs']} epochs at {r['imgsz']} px, CPU.",
        f"Trained on {r['train_images']} generated pictures "
        f"({r['train_objects']} labelled objects), evaluated on "
        f"{r['val_images']} held-out pictures.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| mAP@0.5 | {o['map50']:.3f} |",
        f"| mAP@0.5:0.95 | {o['map50_95']:.3f} |",
        f"| precision | {o['precision']:.3f} |",
        f"| recall | {o['recall']:.3f} |",
        "",
        "## Per class",
        "",
        "| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---|---|---|---|",
    ]
    for name, m in r["per_class"].items():
        lines.append(
            f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['map50']:.3f} | {m['map50_95']:.3f} |"
        )
    lines += [
        "",
        "## The three corpus photos",
        "",
        "| photo | expected | found | confidence | IoU |",
        "|---|---|---|---|---|",
    ]
    for c in r["corpus_photos"]:
        lines.append(
            f"| {c['photo']} | {c['expected']} | {'yes' if c['detected'] else 'no'} | "
            f"{c['confidence']:.2f} | {c['iou']:.2f} |"
        )
    lines += [
        "",
        "These pictures are rendered by the project's own fixture renderers, so "
        "the boxes above are where the renderer drew the object, not a guess.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
