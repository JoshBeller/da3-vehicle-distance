#!/bin/bash
# Submit with: sbatch scripts/greatlakes_job.sbatch
# Edit --account to your course account (check `my_accounts` on Great Lakes).
#SBATCH --job-name=da3_eval
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs
module load python/3.11 cuda
source .venv/bin/activate

python scripts/make_split.py
python scripts/run_inference.py --split eval          # resumable: rerun if the job times out
python scripts/evaluate.py
python scripts/make_plots.py
