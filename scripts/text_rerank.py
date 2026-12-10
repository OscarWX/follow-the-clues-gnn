"""Second-stage text reranking: score the top-K functions of a trained ranker with a text model.

    python scripts/save_scores.py ... --model RelGNN --seed 0
    python scripts/text_rerank.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink \
        --first RelGNN --seed 0 --text-model Alibaba-NLP/gte-reranker-modernbert-base --kind cross --pool 30

For every validation and test issue, the pool is the top ``--pool`` candidates by the first-stage
score. The text model reads the raw issue (title + body) and each candidate's path, name and source
code. ``--kind cross`` is a cross-encoder (one forward pass per issue-function pair); ``--kind bi``
is a bi-encoder (issue and function are embedded separately, score = cosine).

Text scores are saved to cache/rerank/<tag>.pt after every chunk, so the command can be rerun to
continue. The final ranking keeps everything outside the pool in first-stage order and sorts the pool
by ``z(first-stage score) + w * z(text score)``; ``w`` is chosen on the validation issues.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import types
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import run_experiments as R  # noqa: E402
from clues.grepo import Repo  # noqa: E402
from clues.instances import load_caches  # noqa: E402
from clues.metrics import KS  # noqa: E402
from clues.paths import PROJECT_ROOT, read_repo_list  # noqa: E402
from save_scores import scores_path  # noqa: E402

QUERY_PREFIX = {"Salesforce/SweRankEmbed-Small": "Represent this query for searching relevant code: "}
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf"))
SETS = {"val": "validation", "test": "within-repo test", "heldout": "held-out repositories",
        "heldout_test": "held-out repositories, last 20% of issues"}


def pool_of(inst: dict, first: torch.Tensor, k: int) -> torch.Tensor:
    cand = inst["cand"].nonzero().view(-1)
    return cand[first[cand].argsort(descending=True)[:k]]


def node_text(row: dict) -> str:
    attr = row["attr"]
    code = (json.loads(attr) if isinstance(attr, str) else attr or {}).get("code") or ""
    return f"{row['path']}{row['name']}\n{code}"


def _additive_mask(self, attention_mask: torch.Tensor, input_shape=None, *args, **kwargs) -> torch.Tensor:
    """(batch, tokens) 0/1 mask -> (batch, 1, 1, tokens) mask that is added to the attention logits."""
    return (1.0 - attention_mask[:, None, None, :].float()) * torch.finfo(torch.float32).min


class TextModel:
    def __init__(self, name: str, kind: str, q_tokens: int, d_tokens: int, batch: int, trust_remote_code: bool):
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.name, self.kind, self.q_tokens, self.d_tokens, self.batch = name, kind, q_tokens, d_tokens, batch
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
        if kind == "cross":
            self.model = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=trust_remote_code)
        elif trust_remote_code:  # NomicBert-based models (SweRankEmbed, CodeRankEmbed) ship their own model code
            self.model = AutoModel.from_pretrained(name, trust_remote_code=True, safe_serialization=True, add_pooling_layer=False)
            if not hasattr(self.model, "get_extended_attention_mask"):  # removed from transformers 5; the model code calls it
                self.model.get_extended_attention_mask = types.MethodType(_additive_mask, self.model)
        else:
            self.model = AutoModel.from_pretrained(name)
        self.model.float().eval()
        self.doc_emb: dict[str, torch.Tensor] = {}

    def _clip(self, text: str, n: int) -> str:
        ids = self.tok(text, add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
        return self.tok.decode(ids)

    @torch.inference_mode()
    def _embed(self, texts: list[str], n: int) -> torch.Tensor:
        out: list = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=n, return_tensors="pt")
            emb = F.normalize(self.model(**enc)[0][:, 0].float(), dim=1)  # [CLS] pooling
            for i, e in zip(idx, emb):
                out[i] = e
        return torch.stack(out)

    @torch.inference_mode()
    def score(self, query: str, docs: list[str]) -> torch.Tensor:
        if self.kind == "bi":
            new = [d for d in dict.fromkeys(docs) if d not in self.doc_emb]
            if new:
                self.doc_emb.update(zip(new, self._embed(new, self.d_tokens)))
            q = self._embed([QUERY_PREFIX.get(self.name, "") + query], self.q_tokens)[0]
            return torch.stack([self.doc_emb[d] for d in docs]) @ q
        query = self._clip(query, self.q_tokens)
        docs = [self._clip(d, self.d_tokens) for d in docs]
        out = torch.zeros(len(docs))
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok([query] * len(idx), [docs[i] for i in idx], padding=True, truncation=True,
                           max_length=self.q_tokens + self.d_tokens + 8, return_tensors="pt")
            out[idx] = self.model(**enc).logits.view(-1).float()
        return out


def fused_scores(inst: dict, first: torch.Tensor, pool: torch.Tensor, text: torch.Tensor, w: float) -> torch.Tensor:
    """First-stage scores with the pool lifted above everything else and ordered by the fused score."""
    def z(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean()) / (x.std() + 1e-6)

    fused = z(text) if w == float("inf") else z(first[pool]) + w * z(text)
    out = first.clone()
    out[pool] = first.max() + 1 + (fused - fused.min())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--test-repos", nargs="*", default=[])
    ap.add_argument("--first", default="RelGNN", help="first-stage model saved by save_scores.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-model", default="Alibaba-NLP/gte-reranker-modernbert-base")
    ap.add_argument("--kind", choices=("cross", "bi"), default="cross")
    ap.add_argument("--trust-remote-code", action="store_true", help="needed by models that ship their own model code")
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="score at most this many issues per set (random sample); 0 = all")
    ap.add_argument("--q-tokens", type=int, default=384)
    ap.add_argument("--d-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tag", default=None, help="name of the cache and result files (default: derived from the models)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])

    first_all = torch.load(scores_path(args.first, args.seed))
    _, insts = load_caches(repos + args.test_repos)
    split = R.split_instances(insts, args.test_repos)
    rng = random.Random(0)
    chosen = {}
    for key in ("val", "test", "heldout"):
        items = list(split[key])
        if args.limit and len(items) > args.limit:
            items = rng.sample(items, args.limit)
        chosen[key] = items
    picked = {id(i) for v in chosen.values() for i in v}
    chosen["heldout_test"] = [i for i in split["heldout_test"] if id(i) in picked]

    tag = args.tag or re.sub(r"[^A-Za-z0-9]+", "-", f"{args.first}-s{args.seed}-{args.text_model.split('/')[-1]}-k{args.pool}")
    cache_path = PROJECT_ROOT / "cache" / "rerank" / f"{tag}.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = torch.load(cache_path) if cache_path.exists() else {}

    todo = [i for key in ("val", "test", "heldout") for i in chosen[key] if (i["repo"], i["idx"]) not in done]
    if todo and not args.eval_only:
        model = TextModel(args.text_model, args.kind, args.q_tokens, args.d_tokens, args.batch, args.trust_remote_code)
        print(f"{len(todo)} issues to score ({len(done)} already cached), pool {args.pool}, model {args.text_model}", flush=True)
        t, n_pairs = time.time(), 0
        by_repo: dict[str, list[dict]] = {}
        for inst in todo:
            by_repo.setdefault(inst["repo"], []).append(inst)
        n_done = 0
        for name, group in by_repo.items():
            repo = Repo(name)
            issues = {i.idx: i for i in repo.issues}
            pools = [pool_of(inst, first_all[(name, inst["idx"])], args.pool) for inst in group]
            ids = sorted({int(v) for inst, pool in zip(group, pools) for v in inst["nodes"][pool]})
            rows = repo.nodes.select(ids)
            text_of = dict(zip(ids, (node_text(r) for r in rows)))
            model.doc_emb.clear()
            for inst, pool in zip(group, pools):
                docs = [text_of[int(v)] for v in inst["nodes"][pool]]
                done[(name, inst["idx"])] = {"pool": pool, "text": model.score(issues[inst["idx"]].text, docs)}
                n_pairs += len(docs)
                n_done += 1
                if n_done % 20 == 0:
                    torch.save(done, cache_path)
                    rate = n_pairs / (time.time() - t)
                    left = (len(todo) - n_done) * args.pool / rate / 60
                    print(f"  {n_done}/{len(todo)} issues, {rate:.1f} pairs/s, about {left:.0f} min left", flush=True)
            torch.save(done, cache_path)
        print(f"scored {n_pairs} pairs in {(time.time() - t) / 60:.1f} min", flush=True)

    # Evaluation on the issues that have text scores.
    def evaluate(items: list[dict], w: float | None) -> dict:
        def fn(inst: dict) -> torch.Tensor:
            first = first_all[(inst["repo"], inst["idx"])]
            if w is None:
                return first
            d = done[(inst["repo"], inst["idx"])]
            return fused_scores(inst, first, d["pool"], d["text"], w)
        return R.evaluate(fn, items)

    have = {k: [i for i in v if (i["repo"], i["idx"]) in done] for k, v in chosen.items()}
    if not have["val"]:
        sys.exit("no validation issues have text scores yet")
    val = {w: evaluate(have["val"], w) for w in WEIGHTS}
    best_w = max(WEIGHTS, key=lambda w: (val[w]["hit@10"] + val[w]["hit@5"], -w))
    cols = [f"hit@{k}" for k in KS] + ["mrr"]
    head = "| Ranking | " + " | ".join(c.replace("hit", "Hit").replace("mrr", "MRR") for c in cols) + " |"
    lines = [f"# Text reranking: {tag}", "",
             f"First stage: {args.first} (seed {args.seed}). Text model: {args.text_model} ({args.kind}-encoder), "
             f"pool = top {args.pool} of the first stage, issue text up to {args.q_tokens} tokens, function text up to "
             f"{args.d_tokens} tokens. Pool order = z(first stage) + w x z(text); w = {best_w} was chosen on validation "
             "(best Hit@5 + Hit@10).", ""]
    for key, title in SETS.items():
        if not have[key]:
            continue
        rows = {"First stage only": evaluate(have[key], None), "Text score only inside the pool": evaluate(have[key], float("inf")),
                f"Fused, w = {best_w}": evaluate(have[key], best_w)}
        if key == "val":
            rows = {"First stage only": rows["First stage only"], **{f"Fused, w = {w}": val[w] for w in WEIGHTS}}
        ceiling = sum(len(set(i["gold"].tolist()) & set(done[(i["repo"], i["idx"])]["pool"].tolist())) / i["n_gold"]
                      for i in have[key]) / len(have[key])
        lines += [f"**{title}** ({len(have[key])} issues; share of gold inside the pool: {100 * ceiling:.1f}%)", "", head,
                  "| --- |" + " ---: |" * len(cols)]
        lines += [f"| {n} | " + " | ".join(f"{100 * r[c]:.1f}" for c in cols) + " |" for n, r in rows.items()]
        lines.append("")
    out = PROJECT_ROOT / "results" / f"rerank_{tag}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
