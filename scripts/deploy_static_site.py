"""Publish the built site to the gh-pages branch.

GitHub Pages for this repository serves the gh-pages branch, so publishing is
a commit on that branch. Nothing here needs a token of its own: it uses the
credentials git already has in this checkout.

    python scripts/build_static_site.py
    python scripts/deploy_static_site.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
WORK = Path("/tmp/fieldnote-gh-pages")


def run(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"failed: {' '.join(cmd)}")
    if proc.stdout.strip():
        print(proc.stdout.strip()[:1000])


def main() -> int:
    if not (SITE / "index.html").exists():
        raise SystemExit("build the site first: python scripts/build_static_site.py")
    if WORK.exists():
        run(["git", "worktree", "remove", "--force", str(WORK)], ROOT)
        shutil.rmtree(WORK, ignore_errors=True)
    run(["git", "fetch", "origin", "gh-pages:gh-pages", "--force"], ROOT)
    run(["git", "worktree", "add", str(WORK), "gh-pages"], ROOT)

    for item in WORK.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in SITE.iterdir():
        target = WORK / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copyfile(item, target)

    run(["git", "add", "-A"], WORK)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=WORK, capture_output=True, text=True).stdout
    if not status.strip():
        print("nothing to publish")
        return 0
    run(["git", "-c", "user.name=Gunjannnn30", "-c", "user.email=gunjan.workbusiness@gmail.com",
         "commit", "-m", "Publish the Fieldnote demo: the detector running in the browser"], WORK)
    run(["git", "push", "origin", "gh-pages"], WORK)
    print("published to gh-pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
