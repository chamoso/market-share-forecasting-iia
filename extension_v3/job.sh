#!/bin/bash
#SBATCH --job-name=share-v3
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=extension_v3/logs/gpu-%A_%a.out
#SBATCH --error=extension_v3/logs/gpu-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
id=${SLURM_ARRAY_TASK_ID}
if [ "$id" -eq 9 ]; then
  dataset=aviation2026; fold=0
else
  sets=(orange tuna aviation)
  dataset=${sets[$((id / 3))]}; fold=$((id % 3))
fi
srun .venv/bin/python -u extension_v3/run.py --dataset "$dataset" --fold "$fold"
