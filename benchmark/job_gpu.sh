#!/bin/bash
#SBATCH --job-name=share-gpu
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=benchmark/logs/gpu-%A_%a.out
#SBATCH --error=benchmark/logs/gpu-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
sets=(orange tuna aviation)
id=${SLURM_ARRAY_TASK_ID}
srun .venv/bin/python -u benchmark/run_benchmark.py --dataset "${sets[$((id / 3))]}" --fold "$((id % 3))" --family gpu
