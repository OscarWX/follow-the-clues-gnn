"""Where GREPO files live. Set GREPO_DATA_ROOT on the cluster; locally it defaults to ./data/grepo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    env = os.environ.get("GREPO_DATA_ROOT")
    return Path(env) if env else PROJECT_ROOT / "data" / "grepo"


def read_repo_list(path: str | Path) -> list[str]:
    repos = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            repos.append(line)
    return repos


@dataclass(frozen=True)
class RepoPaths:
    repo: str
    root: Path = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.root is None:
            object.__setattr__(self, "root", data_root())

    @property
    def graph(self) -> Path:
        return self.root / "01_graph_construction" / "pyggraph" / f"{self.repo}.timed.pt"

    @property
    def anchor_dir(self) -> Path:
        return self.root / "03_graph_feature_construction" / "rewriter" / self.repo

    @property
    def anchors(self) -> Path:
        return self.anchor_dir / "anchor_node.json"

    @property
    def rewriter(self) -> Path:
        return self.anchor_dir / "rewriter_output_post.json"

    @property
    def content_emb(self) -> Path:
        return self.root / "04_node_content_embeddings" / "get_content_embedding" / self.repo / f"{self.repo}_embeddings.safetensors"

    @property
    def query_emb_dir(self) -> Path:
        return self.root / "05_query_embeddings" / f"query_embeddings_output_{self.repo}"

    @property
    def nodes_dir(self) -> Path:
        return self.root / "01_graph_construction" / "savedata" / "repos" / self.repo

    @property
    def issues_dir(self) -> Path:
        return self.root / "02_pr_issue_data" / "pulldata_re_full_1002" / self.repo
