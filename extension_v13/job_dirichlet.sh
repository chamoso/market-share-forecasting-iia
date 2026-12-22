#!/bin/bash
#SBATCH --job-name=share-v13d
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=extension_v13/logs/dirichlet-%A_%a.out
#SBATCH --error=extension_v13/logs/dirichlet-%A_%a.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
id=${SLURM_ARRAY_TASK_ID}
if [ "$id" -eq 9 ]; then dataset=aviation2026; fold=0
else sets=(orange tuna aviation); dataset=${sets[$((id / 3))]}; fold=$((id % 3)); fi
srun .renv/bin/Rscript extension_v13/dirichlet.R "$dataset" "$fold"
