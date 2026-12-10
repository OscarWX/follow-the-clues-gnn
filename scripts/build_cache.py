"""Build per-issue ranking instances (see ``clues.instances``) for a list of repositories.

    python scripts/build_cache.py --repo-list configs/repos_dev.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clues.instances import CACHE_DIR, build_repo_cache  # noqa: E402
from clues.paths import read_repo_list  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--force", action="store_true", help="rebuild repositories that are already cached")
    args = ap.parse_args()
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])
    for name in repos:
        if (CACHE_DIR / f"{name}.pt").exists() and not args.force:
            print(f"{name}: cached")
            continue
        t = time.time()
        try:
            out = build_repo_cache(name)
        except FileNotFoundError as e:
            print(f"{name}: missing files ({e.filename}), skipped")
            continue
        print(f"{name}: {out.stat().st_size / 1e6:.0f} MB in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
