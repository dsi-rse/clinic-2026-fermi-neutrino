#!/bin/bash
#
# ~9 hour NuGraph3 training test on ONE GPU, full optical dataset.
# Sized to finish well inside one 12 h job (the `general` queue maximum).
#
#   sbatch slurm/test_training.sbatch
#
# Sizing (measured by job 2240596 on the full dataset, batch size 64, --optical):
#   ~0.75 batch/s  ->  6209 train batches/epoch  ->  ~2.3 h/epoch (+ ~40 s validation)
#   4 epochs       ->  ~9.3 h of training, leaving ~2.7 h of slack under the 12 h limit
# The speed was measured over only 50 batches; if you raise --epochs, keep the
# estimate below ~10 h.
#
# --signal and --requeue are kept as a safety net: if the job does hit the
# limit, Lightning checkpoints 90 s before and requeues, and --name/--version
# are fixed below so the next segment resumes in the same
# $NUGRAPH_LOG/<name>/<version>/ directory.  (Requeue/resume itself has not
# been tested on this setup.)
#
# Anything after the script name is appended to the train.py arguments and
# overrides the defaults below (the last occurrence of a flag wins), e.g.
#   sbatch slurm/test_training.sbatch --epochs 3 --name my-test --version r1
#
#SBATCH --job-name=nugraph-test-training
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --open-mode=append
#SBATCH --signal=SIGUSR1@90
#SBATCH --requeue
# k003 and r001 failed CUDA initialisation in jobs run on 2026-10-19 and 2026-10-24
# ("No CUDA GPUs are available" / "CUDA driver initialization failed"); r002 works.
#SBATCH --exclude=k003,r001

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# shellcheck source=../env.sh
source ./env.sh

DATA_PATH="${DATA_PATH:-$NUGRAPH_DATA/nugraph3-dsi.optical.fix.renamed.gnn.h5}"

# --in-feats 8: the dataset has 8 features per hit; train.py's default of 5
# fails in the first validation step with a tensor size mismatch.
#
# --no-lr-scheduler: fixed learning rate (--learning-rate, default 0.001)
# instead of train.py's default OneCycleLR schedule (warm-up then decay to ~0
# over --epochs).  It is a store_true flag, so it cannot be switched back on
# from the command line; delete it here to get the schedule again.  Runs made
# before this change (test-training, oneday-36ep) used the schedule, so their
# metrics are not directly comparable.
srun python external/nugraph/scripts/train.py --device 0 \
    --name test-training --version main \
    --semantic --filter --optical --in-feats 8 \
    --no-lr-scheduler \
    --data-path "$DATA_PATH" \
    --batch-size 64 --epochs 4 \
    "$@"
