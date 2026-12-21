#!/bin/bash
#SBATCH --job-name=share-v9
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-88%4
#SBATCH --output=extension_v9/logs/v9-%A_%a.out
#SBATCH --error=extension_v9/logs/v9-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# 250 real tasks and 16 synthetic tasks, three per array element on one GPU
pids=()
for k in 0 1 2; do
  id=$((3 * SLURM_ARRAY_TASK_ID + k))
  if [ "$id" -lt 250 ]; then
    .venv/bin/python -u extension_v9/run.py --mode real --task "$id" &
  elif [ "$id" -lt 266 ]; then
    .venv/bin/python -u extension_v9/run.py --mode synthetic --task "$((id - 250))" &
  else
    continue
  fi
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
