"""Build the static demo that lives on GitHub Pages.

The demo is deliberately small and honest about what it is:

* it is the same interface the Python service serves, from the same file;
* it carries the trained detector as ONNX and runs it in the browser, so the
  boxes you see are produced on your machine, not baked into a picture;
* the answers it shows are the ones the Python pipeline produced in the
  recorded evaluation (``data/artifacts/eval_report.json``), not new claims;
* a typed question is matched against those recorded questions by word
  overlap. It is not the encoder pipeline, and the page says so.

    python scripts/build_static_site.py

Writes ``docs/``: index.html, data/demo.json, img/, models/, vendor/ort/.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS = ROOT / "site"

DOC_TITLES = {
    "pdf:trane_ysc072_service_manual": "Trane Precedent YSC072 Service Manual",
    "pdf:carrier_48tc_service_manual": "Carrier WeatherMaster 48TC Service Manual",
    "pdf:lennox_xc14_service_manual": "Lennox XC14 Service Manual",
    "pdf:jk_yk_series_installation_manual": "JK YK Series Installation Manual",
    "aud:call_unit7_hp_trip": "Support call: unit 7 tripping on high pressure",
    "aud:call_nameplate_mismatch": "Support call: nameplate does not match the paperwork",
}

STATIC_BOOT = """<script src="vendor/ort/ort.wasm.min.js"></script>
<script>window.FIELDNOTE_STATIC = {
  dataUrl: "data/demo.json",
  modelUrl: "models/fieldnote-detect.onnx",
  ortPath: ""
};</script>
"""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def build_corpus() -> None:
    """Render the manuals and the job-site photos (the calls need a Windows voice)."""
    from fieldnote.fixtures.build import build_corpus as build

    try:
        build(force=True)
    except Exception as exc:  # noqa: BLE001 - the call recordings need PowerShell
        print(f"[static] corpus build stopped early: {type(exc).__name__}: {exc}")
        print("[static] the manuals and photos are what the demo needs; carrying on")


def render_pages(pairs: set[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """Render the cited manual pages to JPEG, one file per page."""
    import fitz

    out_dir = DOCS / "img" / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[tuple[str, int], str] = {}
    corpus = ROOT / "data" / "corpus" / "manuals"
    for source_id, page in sorted(pairs):
        slug = source_id.split(":", 1)[-1]
        pdf = corpus / f"{slug}.pdf"
        if not pdf.exists():
            continue
        doc = fitz.open(pdf)
        if page < 1 or page > doc.page_count:
            continue
        pix = doc[page - 1].get_pixmap(dpi=140)
        name = f"{slug}_p{page:02d}.jpg"
        target = out_dir / name
        pix.save(target, jpg_quality=82)
        made[(source_id, page)] = f"img/pages/{name}"
        doc.close()
    return made


def copy_photos() -> dict[str, str]:
    out_dir = DOCS / "img" / "photos"
    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    photos = ROOT / "data" / "corpus" / "photos"
    if not photos.exists():
        return made
    for path in sorted(photos.glob("*.png")):
        name = path.stem + ".jpg"
        from PIL import Image

        Image.open(path).convert("RGB").save(out_dir / name, quality=88)
        made[f"img:{path.stem}"] = f"img/photos/{name}"
    return made


def build_demo_json() -> dict:
    report = json.loads((ROOT / "data" / "artifacts" / "eval_report.json").read_text())
    rows = report["per_question"]["fieldnote"]

    page_pairs = {
        (r["top_source_id"], int(r["top_page"]))
        for r in rows
        if r.get("top_page") and str(r.get("top_source_id", "")).startswith("pdf:")
    }
    pages = render_pages(page_pairs)
    photos = copy_photos()

    questions = []
    for r in rows:
        source = r.get("top_source_id") or ""
        image = None
        if source.startswith("img:"):
            image = photos.get(source)
        elif source.startswith("pdf:") and r.get("top_page"):
            image = pages.get((source, int(r["top_page"])))
        questions.append(
            {
                "qid": r["qid"],
                "question": r["question"],
                "answer": r["produced"],
                "expected": r["expected"],
                "modality": r.get("citation_modality") or r.get("top_modality"),
                "doc": DOC_TITLES.get(source, source.split(":", 1)[-1].replace("_", " ")),
                "page": r.get("top_page"),
                "snippet": r["produced"][:260],
                "image": image,
                "answerable": r.get("answerable", True),
            }
        )

    return {
        "source": "data/artifacts/eval_report.json, the recorded run of the Python pipeline",
        "questions": questions,
    }


def vendor_runtime() -> None:
    """Copy onnxruntime-web into the site so the page needs no third-party CDN."""
    src = ROOT / "node_modules" / "onnxruntime-web" / "dist"
    if not src.exists():
        print("[static] onnxruntime-web not installed; the page will have no detector")
        return
    out = DOCS / "vendor" / "ort"
    out.mkdir(parents=True, exist_ok=True)
    # Only the build the page actually uses: the single-threaded SIMD pair plus
    # the loader. Shipping every variant costs ~88 MB for no benefit.
    wanted = []
    for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        path = src / name
        if path.exists():
            wanted.append(path)
    seen = set()
    for path in wanted:
        if path.name in seen:
            continue
        seen.add(path.name)
        shutil.copyfile(path, out / path.name)
    print(f"[static] vendored {len(seen)} runtime files")


def write_site() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    html = (ROOT / "fieldnote" / "serve" / "static" / "index.html").read_text(encoding="utf-8")
    html = html.replace("<script>\n(function () {", STATIC_BOOT + "<script>\n(function () {", 1)
    (DOCS / "index.html").write_text(html, encoding="utf-8")

    model = ROOT / "models" / "fieldnote-detect.onnx"
    if model.exists():
        (DOCS / "models").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, DOCS / "models" / "fieldnote-detect.onnx")
    else:
        print("[static] no trained model yet; the demo will say the detector is unavailable")

    (DOCS / ".nojekyll").write_text("", encoding="utf-8")


def main() -> int:
    build_corpus()
    data = build_demo_json()
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / "data" / "demo.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    vendor_runtime()
    write_site()
    with_image = sum(1 for q in data["questions"] if q["image"])
    print(f"[static] {len(data['questions'])} questions, {with_image} with a picture, written to {DOCS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
