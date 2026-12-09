# Notebooks

Exploratory and analysis notebooks. Anything you want to reuse or test belongs
in `src/utils/` instead, imported from here.

`make env` installs [`nbstripout`](https://github.com/kynan/nbstripout), which
strips cell output on commit so that notebooks diff readably and don't bloat
the repository. Commit the code, not the pictures.

## Our notebooks

| Notebook | What it does | Needs |
|---|---|---|
| [`event_display_and_pmt_connectivity.ipynb`](event_display_and_pmt_connectivity.ipynb) | Loads the test split (and optionally a checkpoint) and draws, for one event at a time: event displays of the true and predicted semantic labels, and the PMT–spacepoint connectivity plot (PMTs coloured by sumPE, pmt–pmt and pmt–spacepoint edges). The saved connectivity figure is the `knn = 5` graph for event `r7023_sr514_e25707` | The dataset; a checkpoint is optional (without one, only ground truth is drawn) |
| [`evaluate_inference_dump.ipynb`](evaluate_inference_dump.ipynb) | Per-hit performance of the semantic and filter decoders from an inference dump: per-class summary, class abundance, network confidence, ROC curves, confusion matrices (efficiency / purity), filter-decoder scores. Adapted from upstream `evaluate.ipynb` for the NuGraph3 dump format | The HDF5 file written by `scripts/test.py` (via `slurm/test.sbatch`); set `INFER_H5` to point at it |

### `event_display_and_pmt_connectivity.ipynb`

1. **Checkpoint.** In the "Configure network" cell either edit `DEFAULT_CKPT` or
   export `NUGRAPH_CKPT=/path/to/epoch=N-step=M.ckpt` before starting the kernel.
2. **Step through events.** "Retrieve the next graph" takes the next graph of the
   test split each time it runs; re-run the plotting cells to redraw. The
   "Select example events" cells jump to fixed events from the NuGraph2 paper.
3. **PMT connectivity.** The `SHOW_*` flags switch spacepoints, PMTs, pmt–pmt edges
   and pmt–spacepoint edges on and off. The dataset stores pmt–pmt edges built with
   `knn = 3`; with `REBUILD_PMT_PMT = True` they are rebuilt with `PMT_PMT_KNN`
   (set to 5), to match the `knn = 5` training run. This changes the plot only.
4. **Saving.** The save cells write HTML / PNG / PDF to `plots/evd/`; create that
   directory first.

### `evaluate_inference_dump.ipynb`

Run `slurm/test.sbatch` on a checkpoint first to produce the HDF5 dump, then set
`INFER_H5` in the first cell. Hits labelled `background` are excluded from the
semantic metrics, and classes with no true hits are reported as NaN.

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
