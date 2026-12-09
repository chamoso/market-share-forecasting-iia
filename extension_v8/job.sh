#!/bin/bash
#SBATCH --job-name=share-v8
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-39%4
#SBATCH --output=extension_v8/logs/v8-%A_%a.out
#SBATCH --error=extension_v8/logs/v8-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
srun .venv/bin/python -u extension_v8/run.py --task "$SLURM_ARRAY_TASK_ID"
