#!/bin/bash
#SBATCH --job-name=share-r-setup
#SBATCH --account=usal
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=specialized_baseline/logs/setup-%j.out
#SBATCH --error=specialized_baseline/logs/setup-%j.err
set -euo pipefail
cd /lustre/home/chamoso/paper_market_share_2026
srun /home/chamoso/miniconda3/bin/conda create -y --override-channels -c conda-forge --prefix "$PWD/.renv" r-base=4.4 r-gamboostlss r-dirichletreg r-jsonlite
