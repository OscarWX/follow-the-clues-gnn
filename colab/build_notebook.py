"""Turn colab/notebook_src.py (cells separated by ``# %%`` lines) into the Colab notebook.

    python colab/build_notebook.py

A ``# %% [markdown]`` cell holds Markdown, one ``# `` prefix per line. Every other cell is code.
Keeping the notebook as a plain Python file makes it easy to review and to diff.
"""

from __future__ import annotations

from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent


def main() -> None:
    cells, kind, lines = [], None, []

    def flush() -> None:
        if kind is None:
            return
        text = "\n".join(lines).strip("\n")
        if kind == "markdown":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in (HERE / "notebook_src.py").read_text(encoding="utf-8").split("\n"):
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata.update({
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    })
    out = HERE / "Follow_the_Clues.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
