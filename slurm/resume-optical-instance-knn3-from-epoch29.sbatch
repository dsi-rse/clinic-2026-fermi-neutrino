#!/bin/bash
#
# Resume the knn = 3 optical + instance 40-epoch run (job 2346494, which
# diverged in epoch 33) from its mid-epoch-29 checkpoint, on ONE H200 GPU.
#
#   sbatch slurm/resume-optical-instance-knn3-from-epoch29.sbatch
#
# Sizing (from logs/ and sacct on this cluster):
#   H200 ~4.0-5.5 batch/s -> 6208 train batches/epoch -> ~19-26 min/epoch
#   40 epochs             -> ~13-17 h, i.e. 1-2 segments of the 12 h job limit.
# --signal + --requeue make Lightning checkpoint 90 s before the limit and
# resubmit; the fixed --name/--version below make the next segment resume in
# the same $NUGRAPH_LOG/<name>/<version>/ directory.  When running several
# trainings at once, give each a distinct
# --name/--version or they will overwrite/resume each other's checkpoints.
#
# Anything after the script name is appended to the train.py arguments and
# overrides the defaults below (the last occurrence of a flag wins).
#
#SBATCH --job-name=nugraph-40ep-resume29
#SBATCH --partition=general
#SBATCH --constraint=h200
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
#SBATCH --exclude=k003,r001

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# shellcheck source=../env.sh
source ./env.sh

DATA_PATH="${DATA_PATH:-$NUGRAPH_DATA/nugraph3-dsi.optical.fix.renamed.gnn.h5}"

# --in-feats 8: the dataset has 8 features per hit (train.py's default of 5
# fails at the first validation step).
# --no-lr-scheduler: fixed learning rate, as in test_training.sbatch.  Delete
# it to get train.py's default OneCycleLR schedule over the 40 epochs.
# Resume from the mid-epoch-29 checkpoint (hpc_ckpt_7) of the crashed run (the run
# exploded in epoch 33, and again after resuming from epoch 32).  A NEW --version is used so Lightning's auto-requeue
# hpc_ckpt_* files of the old run (are not auto-picked up.
# --resume is only passed on the first segment; after a requeue the new
# directory contains hpc_ckpt_* and Lightning resumes from those.
OLD_CKPT="$NUGRAPH_LOG/train-40ep-h200/main/hpc_ckpt_7.ckpt"
RUN_DIR="$NUGRAPH_LOG/train-40ep-h200/resume29"
RESUME_ARGS=()
if ! compgen -G "$RUN_DIR/hpc_ckpt_*.ckpt" > /dev/null; then
    RESUME_ARGS=(--resume "$OLD_CKPT")
fi
echo "resume args: ${RESUME_ARGS[*]:-<auto hpc ckpt>}"

srun python external/nugraph/scripts/train.py --device 0 \
    --name train-40ep-h200 --version resume29 "${RESUME_ARGS[@]}" \
    --semantic --filter --instance --particle-loss --optical --in-feats 8 \
    --no-lr-scheduler \
    --data-path "$DATA_PATH" \
    --batch-size 64 --epochs 40 \
    "$@"
