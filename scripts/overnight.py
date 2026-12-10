"""Unattended run of the final-report experiments; progress goes to results/overnight.log.

    python scripts/overnight.py

Stages run one after another, and a failed stage does not stop the next one. Running the
command again continues where it stopped (finished runs are kept in results/<tag>.runs.jsonl).
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ["--repo-list", "configs/repos_milestone.txt", "--test-repos", "geopandas", "streamlink"]
# Each worker holds its own copy of the data (about 2 GB), so 6 workers need about 12 GB of free RAM.
TRAIN = ["--seeds", "5", "--epochs", "40", "--workers", "6", "--threads", "2"]
SCALE_MODELS = ["--models", "MLP on node features (no graph)", "RelGNN"]

STAGES = [
    # every final-report model and ablation: 18 configurations x 5 seeds
    ("final grid", ["scripts/run_experiments.py", *DATA, *TRAIN, "--tag", "final"]),
    # data-scaling curve: the same models trained on the first 5 and 10 of the 15 repositories
    ("scale 5 repos", ["scripts/run_experiments.py", *DATA, *TRAIN, "--tag", "scale5", "--train-repos", "5", *SCALE_MODELS]),
    ("scale 10 repos", ["scripts/run_experiments.py", *DATA, *TRAIN, "--tag", "scale10", "--train-repos", "10", *SCALE_MODELS]),
    # hand-made feature baselines (MLP on scalar features, no message passing)
    ("feature probe", ["scripts/feature_probe.py", *DATA, "--seeds", "5", "--workers", "6", "--tag", "final"]),
]


def main() -> None:
    if sys.platform == "win32":  # keep the PC awake while this runs (a closed lid can still suspend it)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    log_path = ROOT / "results" / "overnight.log"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        def say(msg: str) -> None:
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        for name, args in STAGES:
            say(f"START {name}: python {' '.join(args)}")
            t = time.time()
            proc = subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = proc.wait()
            say(f"{'DONE' if code == 0 else f'FAILED (exit code {code})'} {name} in {(time.time() - t) / 60:.0f} min")
        say("ALL DONE")


if __name__ == "__main__":
    main()
