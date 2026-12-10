"""Build the history side-cache (see ``clues.history``) for repositories that already have a cache.

    python scripts/build_history.py --repo-list configs/repos_milestone.txt --workers 6
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clues.instances import CACHE_DIR  # noqa: E402
from clues.paths import read_repo_list  # noqa: E402


def _build(name: str) -> tuple[str, float, float]:
    import torch

    from clues.history import build_repo_history

    torch.set_num_threads(2)
    t = time.time()
    out = build_repo_history(name, CACHE_DIR)
    return name, Path(out).stat().st_size / 1e6, time.time() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--force", action="store_true", help="rebuild repositories that already have a history cache")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])
    todo = []
    for name in repos:
        if not (CACHE_DIR / f"{name}.pt").exists():
            print(f"{name}: no instance cache, skipped")
        elif (CACHE_DIR / f"{name}.hist.pt").exists() and not args.force:
            print(f"{name}: cached")
        else:
            todo.append(name)
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(_build, name) for name in todo]):
            name, mb, sec = fut.result()
            print(f"{name}: {mb:.0f} MB in {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
