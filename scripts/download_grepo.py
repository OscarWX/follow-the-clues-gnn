"""Download a subset of GREPO from ModelScope, one repository at a time.

The full release is about 1.3 TB, so we only fetch the files our pipeline reads
for the repositories we ask for. Files land under ``<out>/`` with the same
relative paths as on ModelScope, and finished files are skipped on rerun.

Examples:
    python scripts/download_grepo.py --repos scrapy-splash gitingest --dry-run
    python scripts/download_grepo.py --repo-list configs/repos_dev.txt
    python scripts/download_grepo.py --repo-list configs/repos_small.txt --skip content_emb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://modelscope.cn/api/v1/datasets/qingpingmomo/Grepo/repo"
TREE_URL = API + "/tree"

# Each part maps a repository name to the path prefixes that belong to it.
#   graph        PyG graph over the whole commit history (node/edge types, node lifetimes)
#   nodes        node table: path, name, type, source code, call/contain lists
#   anchors      per-issue clue nodes, gold functions/files, and LLM-rewritten queries
#   issues       PR + linked-issue text; anchor key i is row i of this table
#   query_emb    4096-d embeddings of the rewritten queries
#   content_emb  4096-d embeddings of every node's code (by far the largest part)
PARTS = {
    "graph": lambda r: [f"01_graph_construction/pyggraph/{r}.timed.pt"],
    "nodes": lambda r: [f"01_graph_construction/savedata/repos/{r}/"],
    "anchors": lambda r: [f"03_graph_feature_construction/rewriter/{r}/"],
    "issues": lambda r: [f"02_pr_issue_data/pulldata_re_full_1002/{r}/"],
    "query_emb": lambda r: [f"05_query_embeddings/query_embeddings_output_{r}/"],
    "content_emb": lambda r: [f"04_node_content_embeddings/get_content_embedding/{r}/"],
}


def default_out_dir() -> Path:
    env = os.environ.get("GREPO_DATA_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "grepo"


def list_files(cache: Path, refresh: bool = False) -> list[dict]:
    """Return every file in the dataset as {"Path", "Size"} dicts (cached locally)."""
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    files: list[dict] = []
    for page in range(1, 100):
        params = {
            "Revision": "master",
            "Root": "/",
            "Recursive": "True",
            "PageSize": 500,
            "PageNumber": page,
        }
        resp = requests.get(TREE_URL, params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json()["Data"]["Files"] or []
        files += [{"Path": f["Path"], "Size": f["Size"]} for f in batch if f["Type"] != "tree"]
        if len(batch) < 500:
            break
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(files), encoding="utf-8")
    return files


def select(files: list[dict], repo: str, parts: list[str]) -> list[dict]:
    prefixes = [p for part in parts for p in PARTS[part](repo)]
    out = []
    for f in files:
        path = f["Path"]
        if any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes):
            out.append(f)
    return out


def download(path: str, size: int, out_dir: Path, retries: int = 5) -> None:
    dest = out_dir / path
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    params = {"Revision": "master", "FilePath": path}
    for attempt in range(1, retries + 1):
        try:
            done = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(API, params=params, headers=headers, stream=True, timeout=(30, 60)) as r:
                r.raise_for_status()
                mode = "ab" if done and r.status_code == 206 else "wb"
                with open(tmp, mode) as fh:
                    for chunk in r.iter_content(chunk_size=1 << 22):
                        fh.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size mismatch: got {tmp.stat().st_size}, expected {size}")
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccups are common on multi-GB files
            print(f"  retry {attempt}/{retries} for {path}: {exc}", file=sys.stderr)
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"failed to download {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", nargs="*", default=[], help="repository names, e.g. flask")
    ap.add_argument("--repo-list", type=Path, help="text file with one repository name per line")
    ap.add_argument("--out", type=Path, default=default_out_dir(), help="data root (default: $GREPO_DATA_ROOT or ./data/grepo)")
    ap.add_argument("--skip", nargs="*", default=[], choices=list(PARTS), help="parts to leave out")
    ap.add_argument("--dry-run", action="store_true", help="print what would be downloaded and the total size")
    ap.add_argument("--refresh-index", action="store_true", help="re-list the files on ModelScope")
    args = ap.parse_args()

    repos = list(args.repos)
    if args.repo_list:
        for line in args.repo_list.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                repos.append(line)
    if not repos:
        ap.error("give --repos or --repo-list")

    parts = [p for p in PARTS if p not in args.skip]
    files = list_files(args.out / "_index.json", refresh=args.refresh_index)

    grand_total = 0
    for repo in repos:
        chosen = select(files, repo, parts)
        total = sum(f["Size"] for f in chosen)
        grand_total += total
        missing = {p for p in parts if not select(files, repo, [p])}
        note = f"  (missing on ModelScope: {', '.join(sorted(missing))})" if missing else ""
        print(f"{repo}: {len(chosen)} files, {total / 2**30:.2f} GB{note}")
        if args.dry_run:
            continue
        for f in chosen:
            print(f"  {f['Path']} ({f['Size'] / 2**20:.1f} MB)")
            download(f["Path"], f["Size"], args.out)
    print(f"total: {grand_total / 2**30:.2f} GB for {len(repos)} repositories")


if __name__ == "__main__":
    main()
