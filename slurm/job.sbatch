#!/usr/bin/env bash
# Generic SLURM template. Fill in the partition/account for your cluster, then:
#   sbatch slurm/job.sbatch python scripts/inspect_repo.py flask
#SBATCH --job-name=clues
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

# Point this at the cluster's scratch storage; the training subset is ~60 GB.
export GREPO_DATA_ROOT="${GREPO_DATA_ROOT:-$SCRATCH/grepo}"

nvidia-smi || true
echo "Running: $*"
"$@"
