#!/bin/bash
# Amendment W1: shuffled condition order, free checkpoint pool on Klone. Args go to sample_diagnoses_shuf.py.
#SBATCH --account=<account>
#SBATCH --partition=ckpt-all
#SBATCH --gpus-per-node=1
#SBATCH --constraint=l40s|l40|a40|a100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=$THESIS/logs/%x-%A_%a.out
echo "== $(date) host=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
source ~/.thesis_env || echo "warn: thesis_env returned $?"
module load conda/Miniforge3-25.9.1-0 || { echo "module load conda failed"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$THESIS/envs/thesis" || { echo "conda activate failed"; exit 1; }
export CUDA_HOME=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd "$THESIS"
python $THESIS/code/src/sample_diagnoses_shuf.py "$@"
echo "== done $(date)"
