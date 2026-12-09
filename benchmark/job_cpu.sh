#!/bin/bash
#SBATCH --job-name=share-cpu
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=benchmark/logs/cpu-%A_%a.out
#SBATCH --error=benchmark/logs/cpu-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sets=(orange tuna aviation)
id=${SLURM_ARRAY_TASK_ID}
srun .venv/bin/python -u benchmark/run_benchmark.py --dataset "${sets[$((id / 3))]}" --fold "$((id % 3))" --family cpu
