"""A small, labelled picture set for the detector.

The detector needs pictures that show *where* the thing is. Fieldnote's own
corpus is the right source: the job-site photos and the manual figures are
rendered by :mod:`fieldnote.fixtures.render`, so the object in each one has a
position we know exactly rather than one somebody guessed at with a mouse.

Two kinds of picture come out of here:

* **a job-site photo** - a sheet-metal cabinet with a data plate, a gauge or a
  fault display screwed to it, plus pipes and bolts to make it cluttered;
* **a phone photo of a manual page** - a page of print with one figure on it:
  a pressure-temperature chart, a wiring diagram or a spec table.

Each picture is generated fresh from a seed, so the training set and the
held-out set are different pictures of the same kind of scene. The boxes are
written in YOLO format (class, centre x, centre y, width, height, all 0-1).

Nothing here touches the retrieval corpus: these are extra pictures made for
the detector, and the corpus in ``data/corpus`` is left exactly as it was, so
the 40-question evaluation still means what it said.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# The class list is the vocabulary the detector can point at. Keep it short:
# a small number of things it can find reliably beats a long list it half
# knows.
CLASSES: list[str] = [
    "data_plate",
    "pressure_gauge",
    "fault_display",
    "pt_chart",
    "wiring_diagram",
    "spec_table",
]

CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}

SCENE_W, SCENE_H = 640, 480


@dataclass
class Box:
    cls: str
    x0: float
    y0: float
    x1: float
    y1: float

    def to_yolo(self, w: int, h: int) -> str:
        cx = (self.x0 + self.x1) / 2 / w
        cy = (self.y0 + self.y1) / 2 / h
        bw = (self.x1 - self.x0) / w
        bh = (self.y1 - self.y0) / h
        return f"{CLASS_IDS[self.cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = (
        ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
        if bold
        else ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"]
    )
    for name in names:
        for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
            try:
                return ImageFont.truetype(f"{root}/{name}", size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Tiles: the object itself, cut from the project's own renderers
# ---------------------------------------------------------------------------


def _plate_tile(rng: random.Random) -> Image.Image:
    from ..fixtures.render import render_photo_nameplate

    models = ["NP-42", "YSC072", "48TC-A06", "XC14-036"]
    volts = ["460V", "208V", "240V", "575V"]
    img = render_photo_nameplate(
        {
            "model": rng.choice(models),
            "voltage": rng.choice(volts),
            "refrigerant": rng.choice(["R-410A", "R-32", "R-454B"]),
        }
    )
    return img.crop((238, 288, 962, 652))


def _gauge_tile(rng: random.Random) -> Image.Image:
    from ..fixtures.render import render_photo_gauge

    img = render_photo_gauge({"reading": rng.choice([312, 118, 405, 96, 260])})
    return img.crop((150, 120, 850, 820))


def _display_tile(rng: random.Random) -> Image.Image:
    from ..fixtures.render import render_photo_fault_display

    img = render_photo_fault_display({"code": rng.choice(["LP-2", "HP-1", "F-14", "E-07"])})
    return img.crop((110, 110, 890, 660))


def _figure_tile(cls: str, rng: random.Random) -> Image.Image:
    from ..fixtures.render import RENDERERS
    from ..fixtures.spec import FIGURE_FACTS

    wanted = {
        "pt_chart": "r410a_pt_curve",
        "wiring_diagram": "wiring_diagram",
        "spec_table": "capacity_table",
    }[cls]
    candidates = [f for f in FIGURE_FACTS if f.renderer == wanted]
    fig = rng.choice(candidates)
    params = dict(fig.params)
    if wanted == "r410a_pt_curve":
        params["hp_cutout"] = rng.choice([385, 410, 350, 400])
        params["lp_cutout"] = rng.choice([92, 80, 105, 88])
        params["peak"] = rng.choice([425, 450, 400])
    return RENDERERS[wanted](params)


_TILE_CACHE: dict[str, list[Image.Image]] = {}


def tiles_for(cls: str, rng: random.Random, variants: int = 3) -> list[Image.Image]:
    """Three different renderings of each object, built once per process."""
    if cls not in _TILE_CACHE:
        maker = {
            "data_plate": _plate_tile,
            "pressure_gauge": _gauge_tile,
            "fault_display": _display_tile,
            "pt_chart": lambda r: _figure_tile("pt_chart", r),
            "wiring_diagram": lambda r: _figure_tile("wiring_diagram", r),
            "spec_table": lambda r: _figure_tile("spec_table", r),
        }[cls]
        _TILE_CACHE[cls] = [maker(rng) for _ in range(variants)]
    return _TILE_CACHE[cls]


# ---------------------------------------------------------------------------
# Backgrounds
# ---------------------------------------------------------------------------


def _cabinet_background(rng: random.Random, w: int, h: int) -> Image.Image:
    base = rng.randint(60, 110)
    img = Image.new("RGB", (w, h), (base, base + 3, base + 7))
    d = ImageDraw.Draw(img)
    for y in range(h):
        shade = int(base + 26 * (1 - abs(y - h / 2) / (h / 2)))
        d.line([(0, y), (w, y)], fill=(shade, shade + 3, shade + 6))
    # panel ribs
    for x in range(rng.randint(6, 24), w, rng.randint(18, 44)):
        d.line([(x, 0), (x, h)], fill=(base + 14, base + 16, base + 20), width=3)
    # seams and bolts
    for _ in range(rng.randint(1, 3)):
        y = rng.randint(40, h - 40)
        d.line([(0, y), (w, y)], fill=(base - 18, base - 16, base - 12), width=4)
    for _ in range(rng.randint(4, 12)):
        cx, cy = rng.randint(10, w - 10), rng.randint(10, h - 10)
        r = rng.randint(3, 7)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(base + 40, base + 40, base + 44))
    # pipes
    for _ in range(rng.randint(0, 3)):
        if rng.random() < 0.5:
            y = rng.randint(0, h)
            d.rounded_rectangle(
                [-20, y, w + 20, y + rng.randint(8, 26)],
                radius=8,
                fill=(base - 26, base - 22, base - 18),
            )
        else:
            x = rng.randint(0, w)
            d.rounded_rectangle(
                [x, -20, x + rng.randint(8, 26), h + 20],
                radius=8,
                fill=(base - 26, base - 22, base - 18),
            )
    return img


def _page_background(rng: random.Random, w: int, h: int) -> Image.Image:
    paper = rng.randint(226, 246)
    img = Image.new("RGB", (w, h), (paper, paper, paper - 3))
    d = ImageDraw.Draw(img)
    y = rng.randint(10, 30)
    while y < h - 10:
        # a run of print: heading then body lines
        if rng.random() < 0.18:
            d.rectangle([18, y, 18 + rng.randint(120, 300), y + 9], fill=(40, 40, 46))
            y += 22
        else:
            x = 18
            while x < w - 30:
                wlen = rng.randint(24, 90)
                d.rectangle([x, y, min(w - 20, x + wlen), y + 6], fill=(90, 90, 96))
                x += wlen + rng.randint(8, 18)
            y += 14
    return img


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------


def _paste(
    scene: Image.Image, tile: Image.Image, rng: random.Random
) -> tuple[Box, Image.Image]:
    """Paste one object at a random place, size and angle. Returns its box."""
    w, h = scene.size
    scale = rng.uniform(0.22, 0.62)
    tw = max(40, int(w * scale))
    th = max(30, int(tile.height * tw / tile.width))
    if th > h * 0.75:
        th = int(h * 0.75)
        tw = max(40, int(tile.width * th / tile.height))
    obj = tile.resize((tw, th), Image.LANCZOS).convert("RGBA")

    # brightness and colour jitter, so the detector does not key on one shade
    arr = np.asarray(obj).astype(np.float32)
    arr[:, :, :3] *= rng.uniform(0.72, 1.18)
    arr[:, :, :3] += rng.uniform(-14, 14)
    obj = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    angle = rng.uniform(-11, 11)
    obj = obj.rotate(angle, expand=True, resample=Image.BICUBIC)
    ox = rng.randint(4, max(5, w - obj.width - 4))
    oy = rng.randint(4, max(5, h - obj.height - 4))
    scene.paste(obj, (ox, oy), obj)

    # a soft shadow so the object sits on the surface rather than floating
    shadow = Image.new("RGBA", obj.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rectangle([6, 6, obj.width, obj.height], fill=(0, 0, 0, 60))
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    scene.paste(shadow, (ox + 3, oy + 4), shadow)

    box = Box(
        cls="",
        x0=float(ox),
        y0=float(oy),
        x1=float(ox + obj.width),
        y1=float(oy + obj.height),
    )
    return box, scene


def _finish(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.1)))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.normal(0, rng.uniform(2, 9), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=3))
    return img


JOB_CLASSES = ["data_plate", "pressure_gauge", "fault_display"]
PAGE_CLASSES = ["pt_chart", "wiring_diagram", "spec_table"]


def _iou(a: "Box", b: "Box") -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
    return inter / union if union > 0 else 0.0


def make_scene(seed: int, family: str | None = None) -> tuple[Image.Image, list[Box]]:
    """One labelled picture. Same seed, same picture."""
    rng = random.Random(seed)
    family = family or ("job" if rng.random() < 0.62 else "page")
    w, h = SCENE_W, SCENE_H
    if family == "job":
        scene = _cabinet_background(rng, w, h)
        pool = JOB_CLASSES
    else:
        scene = _page_background(rng, w, h)
        pool = PAGE_CLASSES

    boxes: list[Box] = []
    count = rng.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0]
    used: list[str] = []
    for _ in range(count):
        choices = [c for c in pool if c not in used] or pool
        cls = rng.choice(choices)
        used.append(cls)
        tile = rng.choice(tiles_for(cls, rng))
        # try a few placements and keep the first that does not bury an
        # earlier object; two objects on top of each other teach nothing
        for attempt in range(4):
            box, scene = _paste(scene, tile, rng)
            box.cls = cls
            if not any(_iou(box, other) > 0.25 for other in boxes):
                break
        # keep a box only if enough of it is still inside the frame
        box.x0 = max(0.0, box.x0)
        box.y0 = max(0.0, box.y0)
        box.x1 = min(float(w), box.x1)
        box.y1 = min(float(h), box.y1)
        if (box.x1 - box.x0) > 30 and (box.y1 - box.y0) > 20:
            boxes.append(box)

    # occlusion: a pipe or a cable drawn over the top of everything
    if rng.random() < 0.35:
        d = ImageDraw.Draw(scene)
        y = rng.randint(0, h)
        d.rounded_rectangle([-10, y, w + 10, y + rng.randint(6, 18)], radius=6,
                            fill=(58, 60, 64))

    return _finish(scene, rng), boxes


def write_dataset(
    out_dir: Path,
    train: int = 480,
    val: int = 120,
    seed: int = 20261228,
) -> dict:
    """Write a YOLO-format dataset and return a short description of it."""
    out_dir = Path(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    per_class = {name: 0 for name in CLASSES}
    for split, n, offset in (("train", train, 0), ("val", val, 10_000)):
        for i in range(n):
            image, boxes = make_scene(seed + offset + i)
            name = f"{split}_{i:05d}"
            image.save(out_dir / "images" / split / f"{name}.jpg", quality=88)
            lines = [b.to_yolo(image.width, image.height) for b in boxes]
            (out_dir / "labels" / split / f"{name}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            counts[split] += 1
            for b in boxes:
                per_class[b.cls] += 1

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        "path: {p}\ntrain: images/train\nval: images/val\nnames:\n{n}".format(
            p=out_dir.as_posix(),
            n="\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)),
        ),
        encoding="utf-8",
    )
    return {"images": counts, "objects": per_class, "yaml": str(yaml_path)}
