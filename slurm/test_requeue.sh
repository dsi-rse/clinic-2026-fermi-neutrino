#!/bin/bash
#
# ~10 minute check that SLURM requeue + Lightning resume works, so a training
# longer than the 12 h queue limit can continue on its own.
#
#   ./slurm/test_requeue.sh            # `dev` queue (max 10 min, but often has no free node)
#   PARTITION=general ./slurm/test_requeue.sh
#
# It submits slurm/test_training.sbatch with a 4 minute limit.
# SLURM sends SIGUSR1 90 s before the limit (--signal=SIGUSR1@90), so after about
# 2.5 minutes Lightning should write an "hpc_ckpt_*.ckpt", requeue the job, and
# the second run should log "Restored all states from the checkpoint".  The
# requeued job then repeats the cycle, so cancel it once you have seen the resume:
#
#   scancel <jobid>
#
# Check the result in logs/slurm-nugraph-test-training-<jobid>.out (grep for
# "hpc_ckpt" / "Restored all states") and in
# $NUGRAPH_LOG/requeue-check/r1/ (an hpc_ckpt_*.ckpt file).
#
# Run from the repository root.

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

# --time on the command line overrides the 12 h in test_training.sbatch.  The
# name/version are fixed so the requeued run resumes in the same directory.
sbatch --partition="${PARTITION:-dev}" --time=0:04:00 slurm/test_training.sbatch \
    --name requeue-check --version r1
