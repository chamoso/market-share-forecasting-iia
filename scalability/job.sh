#!/bin/bash
#SBATCH --job-name=share-cost
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=scalability/logs/run-%j.out
#SBATCH --error=scalability/logs/run-%j.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun .venv/bin/python -u scalability/run.py
