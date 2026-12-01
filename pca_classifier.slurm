#!/bin/bash
# Submit from this directory so data/ and figures/ resolve:
#   sbatch pca_classifier.slurm

#SBATCH --job-name=pca-clf
#SBATCH --account=spinquest_standard
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=pca_classifier_%j.out
#SBATCH --error=pca_classifier_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

module purge
module load apptainer pytorch/2.9.0

: "${CONTAINERDIR:?CONTAINERDIR is not set}"

apptainer exec --nv --cleanenv \
  --bind "${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}" \
  --pwd "${SLURM_SUBMIT_DIR}" \
  --env MPLBACKEND=Agg \
  --env PYTHONUNBUFFERED=1 \
  --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" \
  "${CONTAINERDIR}/pytorch-2.9.0.sif" \
  python3 pca_classifier.py
