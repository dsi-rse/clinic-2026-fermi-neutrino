#!/bin/bash
#
# Test-step on an existing checkpoint (no training).
#   sbatch slurm/test-checkpoint.sbatch --checkpoint X.ckpt --name my-tag
#
#SBATCH --job-name=nugraph-test
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=k003,r001,m002
#SBATCH --output=logs/slurm-%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ./env.sh
export NUGRAPH_LOG="${NUGRAPH_LOG:-/net/spaces/clinic/fermi2526/logs/$USER}"
srun python scripts/test_checkpoint.py "$@"
