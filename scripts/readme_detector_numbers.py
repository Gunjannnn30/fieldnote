"""Put the detector's measured numbers into the README.

Reads ``data/artifacts/detection_report.json`` (written by
``scripts/train_detector.py``) and replaces the marker in README.md. Nothing
here computes a number; it only formats the ones the training run produced, so
the README cannot drift away from the report.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!--DETECTOR-NUMBERS-->"


def main() -> int:
    report = json.loads((ROOT / "data" / "artifacts" / "detection_report.json").read_text())
    overall = report["overall"]
    lines = [
        "### How good is it, honestly",
        "",
        f"Trained on {report['train_images']} generated pictures "
        f"({report['train_objects']} labelled objects), then scored on "
        f"{report['val_images']} pictures it had never seen.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| mAP@0.5 | {overall['map50']:.3f} |",
        f"| mAP@0.5:0.95 | {overall['map50_95']:.3f} |",
        f"| precision | {overall['precision']:.3f} |",
        f"| recall | {overall['recall']:.3f} |",
        "",
        "| class | precision | recall | mAP@0.5 |",
        "|---|---|---|---|",
    ]
    for name, m in report["per_class"].items():
        lines.append(
            f"| `{name}` | {m['precision']:.3f} | {m['recall']:.3f} | {m['map50']:.3f} |"
        )
    lines += [
        "",
        "The same three pictures the retrieval corpus uses, with the object in "
        "the place the renderer drew it:",
        "",
        "| picture | expected | found | confidence | overlap (IoU) |",
        "|---|---|---|---|---|",
    ]
    for row in report["corpus_photos"]:
        lines.append(
            f"| {row['photo']} | `{row['expected']}` | {'yes' if row['detected'] else 'no'} | "
            f"{row['confidence']:.2f} | {row['iou']:.2f} |"
        )
    lines += [
        "",
        "Read that table as what it is. The pictures are rendered by this "
        "project's own generators, so they are clean, evenly lit and free of "
        "the things a real roof has. A high score here means the detector "
        "learned these objects in these conditions. It does not mean it will "
        "find a corroded valve on a wet roof in February, and the honest next "
        "step is a labelled set of real photographs.",
        "",
    ]
    block = "\n".join(lines)

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if MARKER not in text:
        print("marker not found; README left alone")
        return 1
    text = text.replace(MARKER, block, 1)
    readme.write_text(text, encoding="utf-8")
    print(f"inserted detector numbers: mAP@0.5 {overall['map50']:.3f} on {report['val_images']} held-out pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
