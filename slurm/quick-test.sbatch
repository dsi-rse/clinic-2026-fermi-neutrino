#!/bin/bash
#SBATCH --job-name=quick-test
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:10:00
#SBATCH --output=logs/slurm-%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ./env.sh
hostname
python -c "import torch, nugraph, pynuml; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print(nugraph.__file__)"
