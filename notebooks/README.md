# Notebooks

Exploratory and analysis notebooks. Anything you want to reuse or test belongs
in `src/utils/` instead, imported from here.

`make env` installs [`nbstripout`](https://github.com/kynan/nbstripout), which
strips cell output on commit so that notebooks diff readably and don't bloat
the repository. Commit the code, not the pictures.

## Start from the ones upstream already wrote

NuGraph ships notebooks that are interactive twins of the `scripts/`, in
`external/nugraph/notebooks/`:

| Notebook | What it does |
|---|---|
| `train.ipynb` | Build the data module and model by hand and train interactively — the best way to understand the pieces |
| `plot.ipynb` | Load a checkpoint and draw event displays with predictions overlaid |
| `test.ipynb` | ROC curves and score distributions per semantic class |
| `evaluate.ipynb` | Offline pandas analysis of a `scripts/test.py` inference dump: per-hit efficiency and purity |
| `process.ipynb` | Step through graph construction and truth labelling one event at a time |
| `inference-time.ipynb` | Throughput vs. batch size |

Copy one here before you change it, rather than editing it in place inside the
submodule — the submodule is for NuGraph changes you intend to contribute back.


Notebooks written for this project, such as [`optical_knn7_plot.ipynb`](#optical_knn7_plotipynb), are described at the end of this file.

## Running a notebook

Notebook kernels are real compute: get a compute node first.

```bash
./slurm/interactive.sh            # interactive GPU shell on the dev queue
source env.sh
```

then point VS Code at that node (see the
[clinic Slurm tutorial](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/slurm.md)).
`make env` installs an `ipykernel` in the project environment.

Two conventions worth copying from the upstream notebooks:

```python
%load_ext autoreload
%autoreload 2
```

so your edits in `external/nugraph` take effect without restarting, and

```python
import nugraph as ng
ng.util.setup_env()      # prints the NUGRAPH_* paths it resolved
```

as a first cell, so a notebook that is reading the wrong dataset says so.

## Comparing runs

To pull metrics from a finished sweep into a DataFrame rather than clicking
through TensorBoard:

```python
from utils.runs import list_runs, summarize_runs

runs = list_runs("optical-width")
summarize_runs(runs)
```

See `src/utils/runs.py`.

## optical_knn7_plot.ipynb

Event displays and PMT connectivity for the optical NuGraph3 checkpoint trained with PMT-PMT `knn = 7`. Adapted from NuGraph's `plot.ipynb`.

| | |
|---|---|
| What it shows | True and predicted semantic labels of one test event (one panel per wire plane); the optical graph (PMTs coloured by sumPE, PMT-PMT and PMT-spacepoint edges); the hits that build one spacepoint; PMT sumPE against the number of attached spacepoints; the filter and semantic mistakes of the model on the event |
| Input | `nugraph3-dsi.optical.fix.renamed.gnn.h5` in `$NUGRAPH_DATA`, and the checkpoint set in the "Set model and data to use" cell (an absolute path in my logs folder; edit the cell to use another checkpoint) |
| Output | The plots in the notebook. The "Plot event displays" cell writes four PDF files per event to `output/` (gitignored; PDF export needs `kaleido`) |
| Run on | A compute node (CPU is enough; tested with 2 CPUs and 32 GB), kernel `nugraph (shared env)` |
| Results | The test scores of the checkpoint are in the notebook header |

**Needs two NuGraph changes that are not in this repository yet:** in `transform.py`, the PMT-PMT `knn` is changed from 3 to 7

**Kernel.** The shared conda environment has no Jupyter. What worked for me on the rebuilt cluster, once:

```bash
/net/spaces/clinic/fermi2526/conda/nugraph-25-10/bin/python -m venv --system-site-packages ~/venvs/nugraph-kernel
~/venvs/nugraph-kernel/bin/pip install ipykernel jupyterlab
source env.sh
~/venvs/nugraph-kernel/bin/python -m ipykernel install --user --name nugraph-kernel \
  --display-name "nugraph (shared env)" \
  --env PYTHONPATH "$PYTHONPATH" --env NUGRAPH_DATA "$NUGRAPH_DATA" --env NUGRAPH_DIR "$NUGRAPH_DIR"
```

Then, on a compute node, run `source env.sh` and `~/venvs/nugraph-kernel/bin/jupyter lab --no-browser --ip=0.0.0.0 --port=8888`, and connect VS Code to the printed URL.
