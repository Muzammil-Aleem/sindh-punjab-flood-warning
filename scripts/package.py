"""Create the submission zip: <GroupRollNumbers>_Phase2.zip.

    python scripts/package.py --name 21K-1234_21K-5678

Includes every git-tracked file plus the generated report, diagram and
screenshots. Raw data, model weights, .git, virtual environments and caches are
excluded (they are never git-tracked, and are filtered again here).
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {".git", ".venv", ".venv-py39", "venv", "__pycache__", "data", "models",
                  ".dvc/cache", ".pytest_cache", ".ruff_cache"}
EXTRA = ["submission/phase2/Phase2_Report.pdf", "docs/architecture.png", "docs/architecture.svg"]


def excluded(path):
    parts = set(Path(path).parts)
    return bool(parts & EXCLUDED_PARTS) or path.startswith(".dvc/cache") or path == ".env"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Group roll numbers, e.g. 21K-1234_21K-5678")
    arguments = parser.parse_args()
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    evidence = [str(p.relative_to(ROOT)) for p in (ROOT / "submission/phase2/evidence").glob("*.png")]
    files = sorted({*tracked, *EXTRA, *evidence})
    missing = [name for name in EXTRA if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit(f"Generate these first: {', '.join(missing)}")
    folder = f"{arguments.name}_Phase2"
    destination = ROOT / "submission" / f"{folder}.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            if not excluded(name) and (ROOT / name).is_file():
                archive.write(ROOT / name, f"{folder}/{name}")
    size = destination.stat().st_size / 1e6
    print(f"{destination} ({len(files)} files, {size:.1f} MB)")


if __name__ == "__main__":
    main()
