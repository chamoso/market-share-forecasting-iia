#!/bin/bash
#SBATCH --job-name=share-balzer
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=specialized_baseline/logs/run-%A_%a.out
#SBATCH --error=specialized_baseline/logs/run-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
id=${SLURM_ARRAY_TASK_ID}
if [ "$id" -eq 9 ]; then dataset=aviation2026; fold=0
else sets=(orange tuna aviation); dataset=${sets[$((id / 3))]}; fold=$((id % 3)); fi
srun .renv/bin/Rscript specialized_baseline/run.R "$dataset" "$fold"
