"""Rebuild the final project ZIP without caches or the archive itself."""
from __future__ import annotations

import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "Adaptive_Learning_Path_Recommendation_M1.zip"
TEMP = ROOT / ".Member_1_Environment.repack.tmp.zip"
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".ipynb_checkpoints", "docx_render", ".recovery_C07_C08_20261205", ".recovery_C02_C06_20261205"}
SKIP_NAMES = {ARCHIVE.name, TEMP.name}


def package():
    root = ROOT.resolve()
    target = ARCHIVE.resolve()
    temp = TEMP.resolve()
    if root not in target.parents or root not in temp.parents:
        raise ValueError("archive targets must remain within the project root")
    count = 0
    with ZipFile(TEMP, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if path.name in SKIP_NAMES or any(part in SKIP_DIRS for part in rel.parts):
                continue
            if path.name.startswith(("mdp_page_", "mdp_page-")) and path.suffix == ".png":
                continue
            zf.write(path, rel.as_posix())
            count += 1
    os.replace(TEMP, ARCHIVE)
    return count, ARCHIVE.stat().st_size


if __name__ == "__main__":
    n, size = package()
    print(f"Packaged {n} files -> {ARCHIVE} ({size:,} bytes)")
