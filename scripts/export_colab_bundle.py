"""Pack what the Colab notebook needs into one small file: colab/ftc_bundle.zip.

    python scripts/export_colab_bundle.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink

The raw GREPO download for these 17 repositories is 24 GB, almost all of it 4096-d code
embeddings. The notebook only needs the graphs and the per-issue scalar features that were
computed from those embeddings, so the bundle keeps, per repository:

  * the temporal code graph: node types, the commit range in which each node exists, the
    structural edges (contains / calls / inherits and their reverses), node names;
  * per issue: its text, its time (a commit index), its train / val / test split, and for
    the nodes alive at that time the four text scores, the two history counters, the clue
    nodes and the changed ("gold") functions, all as positions in the alive-node list.

Co-change edges and code embeddings are left out: neither changed the results by more than
about one point (see results/final_*.md), and together they are most of the cache.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from clues.grepo import Repo  # noqa: E402
from clues.instances import CACHE_DIR, STRUCTURAL_EDGES  # noqa: E402
from clues.paths import PROJECT_ROOT, read_repo_list  # noqa: E402

MAX_TEXT = 3000


def export_repo(name: str, held_out: bool) -> dict:
    repo = Repo(name)
    g = repo.graph
    n = g.num_nodes
    keep = torch.isin(g.edge_attr, torch.tensor(STRUCTURAL_EDGES))
    insts = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)["instances"]
    hists = torch.load(CACHE_DIR / f"{name}.hist.pt", weights_only=False)["features"]
    text_of = {i.idx: i.text for i in repo.issues}

    # "test code" and "lines of code" belong to a node, not to an issue; store them once.
    is_test = torch.zeros(n, dtype=torch.bool)
    code_lines = torch.zeros(n, dtype=torch.int32)
    issues = []
    for inst, hist in zip(insts, hists):
        assert inst["idx"] == hist["idx"]
        nodes = inst["nodes"]
        assert torch.equal(nodes, repo.alive(inst_time := int(next(i.time for i in repo.issues if i.idx == inst["idx"]))).nonzero().view(-1))
        is_test[nodes] = hist["is_test"].bool()
        code_lines[nodes] = hist["code_lines"].to(torch.int32)
        issues.append({
            "idx": inst["idx"],
            "time": inst_time,
            "split": "heldout" if held_out else inst["split"],
            "last20": inst["split"] == "test",
            "text": text_of[inst["idx"]][:MAX_TEXT],
            "scores": torch.stack([inst["dense_max"], inst["dense_mean"], inst["bm25_text"], inst["bm25_query"]], 1).half(),
            "churn": hist["churn"].to(torch.int16),
            "age": hist["age"].to(torch.int32),
            "clue_named": inst["seed_ext"].nonzero().view(-1).to(torch.int32),
            "clue_retrieved": inst["seed_inf"].nonzero().view(-1).to(torch.int32),
            "gold": inst["gold"].to(torch.int32),
            "n_gold": int(inst["n_gold"]),
        })
    for inst, hist in zip(insts, hists):  # the per-node values really are the same in every snapshot
        assert torch.equal(is_test[inst["nodes"]], hist["is_test"].bool())
        assert torch.equal(code_lines[inst["nodes"]], hist["code_lines"].to(torch.int32))
    ever_alive = torch.zeros(n, dtype=torch.bool)
    for inst in insts:
        ever_alive[inst["nodes"]] = True
    names = repo.nodes.select_columns(["path", "name"])
    node_name = [f"{p}{nm}" if alive else "" for p, nm, alive in zip(names["path"], names["name"], ever_alive.tolist())]
    return {
        "name": name,
        "held_out": held_out,
        "node_type": g.type.to(torch.uint8),
        "start": g.starttimestamp.to(torch.int32),
        "end": g.endtimestamp.clamp(max=2 ** 31 - 1).to(torch.int32),
        "edge_index": g.edge_index[:, keep].to(torch.int32),
        "edge_type": g.edge_attr[keep].to(torch.uint8),
        "node_name": node_name,
        "is_test": is_test,
        "code_lines": code_lines,
        "issues": issues,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--test-repos", nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "colab" / "ftc_bundle.zip")
    args = ap.parse_args()
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])
    bundle = {}
    for name in repos + args.test_repos:
        bundle[name] = export_repo(name, name in args.test_repos)
        r = bundle[name]
        print(f"{name:30s} {r['node_type'].numel():8d} nodes {r['edge_type'].numel():9d} edges {len(r['issues']):5d} issues", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".pt")
    torch.save(bundle, raw)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(raw, raw.name)
    print(f"{raw.name}: {raw.stat().st_size / 2**20:.0f} MB; {args.out.name}: {args.out.stat().st_size / 2**20:.0f} MB")
    raw.unlink()


if __name__ == "__main__":
    main()
