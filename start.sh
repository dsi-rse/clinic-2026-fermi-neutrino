#!/bin/bash
#
# Start Jupyter Lab on a compute node.  Run this *after* getting a node:
#
#   PARTITION=general TIME=1:00:00 CPUS=4 MEM_PER_CPU=4G ./slurm/interactive.sh
#   source start.sh        # <-- source it so the conda env stays active
#
# Then copy the URL with the token into VS Code
# (Select Kernel -> Existing Jupyter Server) and pick "NuGraph (shared env)".
# Stop with Ctrl-C, then `exit` to release the node.

# Resolve the repo root from this file's location.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Refuse to run on the login node.
case "$(hostname)" in
    fe*)
        echo "start.sh: this is a login node ($(hostname)); get a compute node first:" >&2
        echo "          ./slurm/interactive.sh" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

cd "$ROOT" || return 1
export NUGRAPH_ENV="${NUGRAPH_ENV:-/net/spaces/clinic/fermi2526/conda/nugraph-25-10}"
source env.sh

# One-time kernel registration; skipped if it already exists.
if ! jupyter kernelspec list 2>/dev/null | grep -q " nugraph "; then
    python -m pip install --user ipykernel   # 'pip' script has a stale shebang after the cluster rebuild
    python -m ipykernel install --user --name nugraph --display-name "NuGraph (shared env)"
fi

echo "Running on $(hostname) -- job ${SLURM_JOB_ID:-unknown}"
if command -v uv >/dev/null 2>&1; then
    uv sync
    uv run jupyter lab --no-browser --ip=0.0.0.0 --port="${PORT:-8888}"
else
    # no uv on this node: use the project's existing .venv (it already has jupyterlab)
    echo "start.sh: uv not found, using $ROOT/.venv/bin/jupyter-lab"
    "$ROOT/.venv/bin/jupyter-lab" --no-browser --ip=0.0.0.0 --port="${PORT:-8888}"
fi
