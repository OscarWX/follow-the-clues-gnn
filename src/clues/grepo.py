"""Load one GREPO repository: code graph, node table, and issues with clues and labels.

Layout facts (checked on scrapy-splash, 2026-11-01):
  * The graph covers the repository's whole commit history. A node is alive at
    issue time t when ``starttimestamp <= t < endtimestamp``.
  * Anchor key i (a string) is row i of ``pulldata_re_full_1002/<repo>``.
  * Edge types come in (relation, reverse) pairs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property

import torch
from torch_geometric.data import Data

from .paths import RepoPaths

NODE_TYPES = {0: "directory", 1: "file", 2: "module", 3: "class", 4: "function"}
# 2/3 is inferred to be "calls": its count (5,326) is close to but not equal to the node table's
# call lists (4,217) on scrapy-splash. The other pairs match the node table exactly.
EDGE_TYPES = {
    0: "contains", 1: "contained_by",
    2: "calls", 3: "called_by",
    4: "inherits", 5: "inherited_by",
    6: "previous_version", 7: "next_version",
}


@dataclass
class Issue:
    repo: str
    idx: int
    time: int
    text: str  # linked GitHub issue(s): title + body only, never the fixing PR
    queries: list[str]
    extractor_anchors: list[int]
    inferer_anchors: list[int]
    gold_funcs: list[int]
    gold_files: list[int]
    meta: dict = field(default_factory=dict)

    @property
    def anchors(self) -> list[int]:
        return sorted(set(self.extractor_anchors) | set(self.inferer_anchors))


def _parse_issue_info(raw) -> list[dict]:
    """``issues_info`` is a JSON object, a list, or several objects back to back."""
    if not raw:
        return []
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    out, pos, dec = [], 0, json.JSONDecoder()
    raw = raw.strip()
    while pos < len(raw):
        try:
            obj, end = dec.raw_decode(raw, pos)
        except json.JSONDecodeError:
            break
        out.extend(obj if isinstance(obj, list) else [obj])
        pos = end
        while pos < len(raw) and raw[pos] in " \n\r\t,;":
            pos += 1
    return [o for o in out if isinstance(o, dict)]


def _flatten(x) -> list[int]:
    if x is None:
        return []
    if isinstance(x, int):
        return [x]
    return [int(v) for item in x for v in _flatten(item)]


def _fix_inferer_positions(inferer: list[int], alive: torch.Tensor) -> list[int]:
    """Some files store inferer anchors as positions in the alive-node list, not node ids.

    Same rule as GREPO's ``_maybe_fix_inferer_anchor_positions``: if fewer than half
    of them are alive nodes, read them as positions and map back to node ids.
    """
    if not inferer:
        return inferer
    alive_ids = alive.nonzero().view(-1).tolist()
    alive_set = set(alive_ids)
    if sum(v in alive_set for v in inferer) / len(inferer) >= 0.5:
        return inferer
    return [alive_ids[p] for p in inferer if 0 <= p < len(alive_ids)]


class Repo:
    def __init__(self, name: str, paths: RepoPaths | None = None):
        self.name = name
        self.paths = paths or RepoPaths(name)

    @cached_property
    def graph(self) -> Data:
        g = torch.load(self.paths.graph, map_location="cpu", weights_only=False)
        g.num_nodes = int(g.type.numel())
        return g

    @cached_property
    def nodes(self):
        """HuggingFace dataset with columns id, path, name, type, attr (JSON with "code"), call, contain, ..."""
        from datasets import load_from_disk

        return load_from_disk(str(self.paths.nodes_dir))

    def alive(self, t: int) -> torch.Tensor:
        g = self.graph
        return (g.starttimestamp <= t) & (t < g.endtimestamp)

    def node_label(self, i: int) -> str:
        row = self.nodes[int(i)]
        return f"{row['path']}{row['name']}" or "/"

    @cached_property
    def issues(self) -> list[Issue]:
        from datasets import load_from_disk

        anchors = json.loads(self.paths.anchors.read_text(encoding="utf-8"))
        rewriter = json.loads(self.paths.rewriter.read_text(encoding="utf-8"))
        prs = load_from_disk(str(self.paths.issues_dir)) if self.paths.issues_dir.exists() else None
        n = self.graph.num_nodes
        out = []
        for key, a in anchors.items():
            idx = int(key)
            gold = [v for v in _flatten(a.get("patch_related_node_ids")) if 0 <= v < n]
            if not gold:
                continue
            text, meta = "", {}
            if prs is not None and idx < len(prs):
                row = prs[idx]
                linked = _parse_issue_info(row["issues_info"])
                text = "\n\n".join(f"{i.get('title', '')}\n{i.get('body', '') or ''}".strip() for i in linked)
                meta = {"pr_number": row["number"], "issue_numbers": [i.get("number") for i in linked],
                        "base_commit": row["base_commit_sha"]}
            out.append(
                Issue(
                    repo=self.name,
                    idx=idx,
                    time=int(a["issue_time"]),
                    text=text,
                    queries=list((rewriter.get(key) or {}).get("query") or []),
                    extractor_anchors=[v for v in _flatten(a.get("extractor_anchor_nodes")) if 0 <= v < n],
                    inferer_anchors=_fix_inferer_positions(
                        list(dict.fromkeys(_flatten(a.get("inferer_anchor_nodes")))), self.alive(int(a["issue_time"]))
                    ),
                    gold_funcs=gold,
                    gold_files=[v for v in _flatten(a.get("tarfiles_ids")) if 0 <= v < n],
                    meta=meta,
                )
            )
        return sorted(out, key=lambda i: i.idx)

    def split(self, test_frac: float = 0.2) -> tuple[list[Issue], list[Issue]]:
        """GREPO's within-repo split: the last ``test_frac`` of issues by index are test."""
        issues = self.issues
        if not issues:
            return [], []
        cut = issues[min(int((1 - test_frac) * len(issues)), len(issues) - 1)].idx
        return [i for i in issues if i.idx < cut], [i for i in issues if i.idx >= cut]
