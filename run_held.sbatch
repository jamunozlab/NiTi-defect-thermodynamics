#!/bin/bash
#SBATCH --job-name=HELD
#SBATCH --partition=medium
#SBATCH --account=jakar_partner_physj
#SBATCH --qos=jakar_medium_physj
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=held-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /work/$USER/niti_defects/venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t sims < "$1"
python -u etl_experiment_held.py "${sims[$SLURM_ARRAY_TASK_ID]}"
