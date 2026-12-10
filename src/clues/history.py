"""Change history of one repository, read from GREPO's version links.

GREPO stores every version of every code entity as its own node. Edge type 6 links
a version to the one before it, ``starttimestamp`` is the index of the commit that
created the version, and the node table's ``modified`` column says whether the code
itself changed (a version is also re-created, unmodified, whenever its file changes).

From this we derive, for an issue whose snapshot is commit ``t``, using only commits
``<= t`` (so nothing here can see the fix):

  * ``churn``: how many times each alive function or class had its code changed
  * ``age``: commits since its last code change
  * co-change edges: for each alive candidate, the candidates whose code most often
    changed in the same commits (cosine similarity of their commit sets)
  * ``module``: the file-level ancestor of each alive node (for file-level pooling)
  * issue memory: how similar the current issue is to earlier issues whose fix
    changed this function, counting only fixes that landed at or before ``t``
"""

from __future__ import annotations

import json

import torch

from .grepo import Repo

CODE_TYPES = (3, 4)
MODULE_TYPE = 2
MAX_COMMIT_SIZE = 50   # larger commits (bulk refactors, first import) say little about coupling
TOP_PARTNERS = 10
NEVER = 2 ** 62


def module_of(edge_index: torch.Tensor, edge_type: torch.Tensor, ntype: torch.Tensor) -> torch.Tensor:
    """Local index of each node's enclosing module (its ``.py`` file); other nodes map to themselves."""
    n = ntype.numel()
    contains = edge_type == 0  # parent -> child
    parent = torch.full((n,), -1, dtype=torch.long)
    parent[edge_index[1, contains]] = edge_index[0, contains]
    f = torch.arange(n)
    for _ in range(16):
        up = (ntype[f] > MODULE_TYPE) & (parent[f] >= 0)
        if not up.any():
            break
        f = torch.where(up, parent[f], f)
    return f


class RepoHistory:
    def __init__(self, repo: Repo):
        g = repo.graph
        n = g.num_nodes
        table = repo.nodes
        self.start, self.end = g.starttimestamp, g.endtimestamp
        self.modified = torch.tensor([str(m) == "True" for m in table["modified"]])
        self.commit_index: dict[str, int] = {}  # commit sha -> commit index, for commits that created a version
        for sha, t in zip(table["start_commit"], self.start.tolist()):
            self.commit_index.setdefault(sha, t)
        newer, older = g.edge_index[:, g.edge_attr == 6]
        has_prev = torch.zeros(n, dtype=torch.bool)
        has_prev[newer] = True
        self.next = torch.full((n,), -1, dtype=torch.long)
        self.next[older] = newer

        # Lineage id = the oldest version of the entity (pointer jumping along "previous").
        root = torch.arange(n)
        root[newer] = older
        while True:
            jumped = root[root]
            if torch.equal(jumped, root):
                break
            root = jumped
        self.lineage = root

        # A change event: a function or class is created, or its code is modified.
        is_code = torch.isin(g.type, torch.tensor(CODE_TYPES))
        event = is_code & (self.modified | ~has_prev)
        order = self.start[event].argsort(stable=True)
        self.ev_commit = self.start[event][order]
        self.ev_lineage = root[event][order]

        self.is_test = torch.tensor(["test" in (p or "").lower() for p in table["path"]])
        lines = []
        for a in table["attr"]:
            try:
                code = json.loads(a).get("code", "") if a else ""
            except (json.JSONDecodeError, TypeError, AttributeError):
                code = ""
            lines.append((code or "").count("\n") + 1 if code else 0)
        self.code_lines = torch.tensor(lines, dtype=torch.long)

    def fix_commit(self, gold: torch.Tensor, after: int) -> int:
        """Estimate the commit at which an issue's fix landed.

        The fix is built on the pull request's base commit, so it lands after ``after``
        (the later of the issue snapshot and that base). For each changed entity we take
        the first commit after ``after`` that modifies or deletes it, and return the commit
        most of them agree on (the latest one on ties). ``NEVER`` if no entity changes again,
        in which case the issue is never used as memory.
        """
        votes: dict[int, int] = {}
        for v in gold.tolist():
            landed = None
            while self.next[v] >= 0:
                v = int(self.next[v])
                if self.modified[v] and int(self.start[v]) > after:
                    landed = int(self.start[v])
                    break
            else:
                if after < int(self.end[v]) < NEVER:  # deleted
                    landed = int(self.end[v])
            if landed is not None:
                votes[landed] = votes.get(landed, 0) + 1
        if not votes:
            return NEVER
        top = max(votes.values())
        return max(c for c, k in votes.items() if k == top)

    def features(self, t: int, nodes: torch.Tensor, cand: torch.Tensor) -> dict:
        """History features of the snapshot at commit ``t``; ``nodes`` are global ids, ``cand`` a mask over them."""
        n = nodes.numel()
        k = int(torch.searchsorted(self.ev_commit, torch.tensor(t), right=True))
        ev_c, ev_l = self.ev_commit[:k], self.ev_lineage[:k]
        loc = torch.full((self.lineage.numel(),), -1, dtype=torch.long)
        loc[self.lineage[nodes]] = torch.arange(n)
        ev_loc = loc[ev_l]
        alive_ev = ev_loc >= 0

        churn = torch.bincount(ev_loc[alive_ev], minlength=n)
        last = torch.full((n,), -1, dtype=torch.long).scatter_reduce(0, ev_loc[alive_ev], ev_c[alive_ev], "amax")
        age = torch.where(last >= 0, t - last, t - self.start[nodes].clamp(max=t))

        # Co-change among alive candidates, over small commits only.
        commits, inv = ev_c.unique(return_inverse=True)
        size = torch.bincount(inv, minlength=commits.numel())
        pos = torch.full((n,), -1, dtype=torch.long)
        cand_idx = cand.nonzero().view(-1)
        pos[cand_idx] = torch.arange(cand_idx.numel())
        col = torch.where(alive_ev, pos[ev_loc.clamp(min=0)], torch.tensor(-1))
        use = (col >= 0) & (size[inv] >= 2) & (size[inv] <= MAX_COMMIT_SIZE)
        rows, row_inv = inv[use].unique(return_inverse=True)
        edge_index = torch.empty(2, 0, dtype=torch.long)
        weight = torch.empty(0)
        if rows.numel() and cand_idx.numel() > 1:
            b = torch.zeros(rows.numel(), cand_idx.numel())
            b[row_inv, col[use]] = 1.0
            b = b[b.sum(1) >= 2]
            if b.shape[0]:
                c = b.T @ b
                d = c.diagonal().clamp(min=1).sqrt()
                cos = c / d[:, None] / d[None, :]
                cos.fill_diagonal_(0)
                w, j = cos.topk(min(TOP_PARTNERS, cos.shape[1]), dim=1)
                i = torch.arange(cos.shape[0])[:, None].expand_as(j)
                keep = w > 0
                edge_index = torch.stack([cand_idx[j[keep]], cand_idx[i[keep]]])  # partner -> node
                weight = w[keep]
        return {
            "churn": churn.clamp(max=32000).short(),
            "age": age.clamp(max=2 ** 31 - 1).int(),
            "cc_edge_index": edge_index.int(),
            "cc_weight": weight.half(),
            "is_test": self.is_test[nodes],
            "code_lines": self.code_lines[nodes].clamp(max=32000).short(),
        }


def issue_memory(history: RepoHistory, instances: list[dict], times: dict[int, int], bases: dict[int, int]) -> list[dict]:
    """For each instance, per-node similarity to earlier issues whose fix changed that node.

    ``mem_*_online`` uses every issue of the repository whose fix landed at or before the
    current snapshot; ``mem_*_train`` uses only training-split issues. ``sum`` adds
    ``relu(cos) ** 4`` over those issues and ``max`` keeps the largest cosine.
    ``bases`` maps an issue to the commit index of its pull request's base (missing = unknown).
    """
    q = torch.stack([i["qemb"].float() for i in instances])
    q = torch.nn.functional.normalize(q, dim=1)
    sim = q @ q.T
    landed = torch.tensor([
        history.fix_commit(i["nodes"][i["gold"]], max(times[i["idx"]], bases.get(i["idx"], -1))) for i in instances
    ])
    is_train = torch.tensor([i["split"] == "train" for i in instances])
    owner = torch.cat([torch.full((i["gold"].numel(),), j, dtype=torch.long) for j, i in enumerate(instances)])
    lineage = torch.cat([history.lineage[i["nodes"][i["gold"]]] for i in instances])
    out = []
    for a, inst in enumerate(instances):
        t = times[inst["idx"]]
        lin = history.lineage[inst["nodes"]]
        feats = {}
        for tag, pool in (("online", torch.ones_like(is_train)), ("train", is_train)):
            ok = (landed <= t) & pool
            ok[a] = False
            use = ok[owner]
            w = sim[a, owner[use]].clamp(min=0)
            total = torch.zeros(history.lineage.numel()).index_add_(0, lineage[use], w ** 4)
            best = torch.zeros(history.lineage.numel()).scatter_reduce(0, lineage[use], w, "amax")
            feats[f"mem_sum_{tag}"] = total[lin].half()
            feats[f"mem_max_{tag}"] = best[lin].half()
        out.append(feats)
    return out


def build_repo_history(name: str, cache_dir) -> str:
    """Write ``<cache>/<repo>.hist.pt``: one feature dict per instance of ``<cache>/<repo>.pt``, same order."""
    repo = Repo(name)
    history = RepoHistory(repo)
    instances = torch.load(cache_dir / f"{name}.pt", weights_only=False)["instances"]
    times = {i.idx: i.time for i in repo.issues}
    bases = {i.idx: history.commit_index[i.meta["base_commit"]] for i in repo.issues
             if i.meta.get("base_commit") in history.commit_index}
    memory = issue_memory(history, instances, times, bases)
    feats = []
    for inst, mem in zip(instances, memory):
        f = history.features(times[inst["idx"]], inst["nodes"], inst["cand"])
        f["module"] = module_of(inst["edge_index"], inst["edge_type"], inst["ntype"]).int()
        f.update(mem)
        f["idx"] = inst["idx"]
        feats.append(f)
    out = cache_dir / f"{name}.hist.pt"
    torch.save({"repo": name, "features": feats}, out)
    return str(out)
