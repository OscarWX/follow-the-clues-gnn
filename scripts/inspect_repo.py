"""Print what GREPO stores for one repository: graph, clues/labels, queries, embeddings, issues.

    python scripts/inspect_repo.py scrapy-splash
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clues.paths import RepoPaths  # noqa: E402


def show_tensor(name: str, value) -> None:
    if torch.is_tensor(value):
        print(f"  {name}: tensor{tuple(value.shape)} {value.dtype}")
    elif isinstance(value, (list, tuple)):
        print(f"  {name}: {type(value).__name__}[{len(value)}] first={value[:3]!r}")
    else:
        print(f"  {name}: {type(value).__name__} {str(value)[:120]!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    args = ap.parse_args()
    p = RepoPaths(args.repo)

    print(f"== graph: {p.graph}")
    g = torch.load(p.graph, map_location="cpu", weights_only=False)
    print(f"  type={type(g).__name__} num_nodes={g.num_nodes} num_edges={g.num_edges}")
    for key in g.keys():
        show_tensor(key, g[key])
    if getattr(g, "edge_attr", None) is not None:
        counts = collections.Counter(g.edge_attr.view(-1).tolist())
        print(f"  edge_attr value counts: {dict(sorted(counts.items()))}")
    for key in ("node_type", "type", "x_type"):
        if key in g.keys() and torch.is_tensor(g[key]):
            print(f"  {key} value counts: {dict(sorted(collections.Counter(g[key].view(-1).tolist()).items()))}")

    print(f"\n== anchors/labels: {p.anchors}")
    anchors = json.loads(p.anchors.read_text(encoding="utf-8"))
    print(f"  {len(anchors)} issues; keys of first: {list(next(iter(anchors.values())).keys())}")
    first_id, first = next(iter(anchors.items()))
    for k, v in first.items():
        print(f"    [{first_id}] {k}: {str(v)[:150]}")

    print(f"\n== rewritten queries: {p.rewriter}")
    rew = json.loads(p.rewriter.read_text(encoding="utf-8"))
    item = rew.get(first_id) or next(iter(rew.values()))
    print(f"  {len(rew)} issues; keys: {list(item.keys())}")
    for k, v in item.items():
        print(f"    {k}: {str(v)[:200]}")

    for label, path in (("node content embeddings", p.content_emb), ("query embeddings", p.query_emb_dir)):
        print(f"\n== {label}: {path}")
        files = [path] if path.is_file() else sorted(path.glob("*.safetensors")) if path.exists() else []
        for f in files:
            with safe_open(str(f), framework="pt") as fh:
                for key in list(fh.keys())[:5]:
                    print(f"  {f.name}:{key} shape={fh.get_slice(key).get_shape()}")
        for idx in sorted(path.parent.glob("*index*.json")) if path.is_file() else sorted(path.glob("*.json")) if path.exists() else []:
            data = json.loads(idx.read_text(encoding="utf-8"))
            sample = list(data.items())[:3] if isinstance(data, dict) else data[:3]
            print(f"  {idx.name}: {type(data).__name__}[{len(data)}] sample={str(sample)[:200]}")

    print(f"\n== raw issues: {p.issues_dir}")
    if p.issues_dir.exists():
        from datasets import load_from_disk

        ds = load_from_disk(str(p.issues_dir))
        print(f"  {len(ds)} rows; columns: {ds.column_names}")
        row = ds[0]
        for k in ds.column_names:
            print(f"    {k}: {str(row[k])[:150]!r}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
