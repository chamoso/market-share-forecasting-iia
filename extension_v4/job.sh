#!/bin/bash
#SBATCH --job-name=share-v4
#SBATCH --account=usal
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=extension_v4/logs/v4-%A_%a.out
#SBATCH --error=extension_v4/logs/v4-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pairs=(orange:0 orange:1 orange:2 tuna:0 tuna:1 tuna:2 aviation:0 aviation:1 aviation:2 aviation2026:0)
id=${SLURM_ARRAY_TASK_ID}
entry=${pairs[$((id / 3))]}
srun .venv/bin/python -u extension_v4/run.py --dataset "${entry%%:*}" --fold "${entry##*:}" --seed "$((id % 3))"
