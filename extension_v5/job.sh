#!/bin/bash
#SBATCH --job-name=share-v5
#SBATCH --account=usal
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=extension_v5/logs/v5-%A_%a.out
#SBATCH --error=extension_v5/logs/v5-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
id=${SLURM_ARRAY_TASK_ID}
srun .venv/bin/python -u extension_v5/run.py --fold "$((id / 3))" --seed "$((id % 3))"
