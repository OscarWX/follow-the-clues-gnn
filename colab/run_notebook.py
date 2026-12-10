"""Execute colab/Follow_the_Clues.ipynb locally and save it with its outputs.

    python colab/build_notebook.py
    python colab/run_notebook.py                 # quick mode, the notebook's default
    python colab/run_notebook.py --full          # all 15 training repositories (about 35 min on 6 CPU threads)

The data bundle (colab/ftc_bundle.zip, from scripts/export_colab_bundle.py) must be next to the
notebook. ``--full`` runs the full experiment; the saved notebook keeps the original
``FULL_RUN = False`` line.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SWITCH = "FULL_RUN = False"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="limit the CPU threads of the kernel (0 = no limit)")
    ap.add_argument("--out", type=Path, default=HERE / "Follow_the_Clues.ipynb")
    args = ap.parse_args()
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)

    nb = nbformat.read(HERE / "Follow_the_Clues.ipynb", as_version=4)
    switch_cell = next(c for c in nb.cells if c.cell_type == "code" and SWITCH in c.source)
    if args.full:
        switch_cell.source = switch_cell.source.replace(SWITCH, "FULL_RUN = True")
    start = time.time()
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    switch_cell.source = switch_cell.source.replace("FULL_RUN = True", SWITCH)
    nbformat.write(nb, args.out)
    print(f"executed in {(time.time() - start) / 60:.1f} min, wrote {args.out}")


if __name__ == "__main__":
    main()
