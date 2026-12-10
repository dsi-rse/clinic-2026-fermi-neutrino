# Notebooks

Exploratory and analysis notebooks. Anything you want to reuse or test belongs
in `src/utils/` instead, imported from here.

`make env` installs [`nbstripout`](https://github.com/kynan/nbstripout), which
strips cell output on commit so that notebooks diff readably and don't bloat
the repository. Commit the code, not the pictures.

## Our notebooks

Functions and long code live in [`src/utils/`](../src/utils) and are imported
into the notebooks.

| Notebook | What it does | Helpers |
|---|---|---|
| [`plot_knn5.ipynb`](plot_knn5.ipynb) | Event displays (true and predicted labels) and the PMT–spacepoint connectivity plot for one test event; the saved figure is the `knn = 5` graph of `r7023_sr514_e25707`. Set `NUGRAPH_CKPT` to add predictions | `pmt_connectivity.py`, `model_loading.py`, `prediction_summary.py` |
| [`evaluate_inference_dump.ipynb`](evaluate_inference_dump.ipynb) | Per-hit semantic and filter metrics (efficiency, purity, ROC, confusion matrices) from the HDF5 dump of `slurm/test.sbatch`. Set `INFER_H5` to the dump | `inference_metrics.py` |
| [`baseline_plot.ipynb`](baseline_plot.ipynb) | Visualizes and evaluates the `fixed-lr-40ep` baseline NuGraph3 run (the team's benchmark) on five test events: per-event scores, true vs. predicted labels, and the PMT/spacepoint graph | `baseline_events.py` |
| [`optical_knn7_plot.ipynb`](optical_knn7_plot.ipynb) | Event displays (true and predicted semantic labels), the optical graph (PMTs coloured by sumPE, PMT–PMT `knn = 7` and PMT–spacepoint edges), the hits behind one spacepoint and per-event model mistakes, for the optical checkpoint `epoch=39-step=248320.ckpt`. Edit the "Set model and data to use" cell to use another checkpoint. Example displays are in `output/optical_knn7/` | `optical_plots.py` |
| [`optical_baseline_knn3_event_displays.ipynb`](optical_baseline_knn3_event_displays.ipynb) | Event displays (true and predicted semantic labels) for five test events, per-event filter and labeling scores, and the optical graph (PMTs coloured by summed light, PMT–PMT `knn = 3` and spacepoint–PMT edges), for the optical baseline checkpoint `epoch=39-step=248321.ckpt` (optical + instance, 6 input features). Edit `ed.CHECKPOINT` to use another checkpoint. Outputs are saved in the notebook; the PNGs it writes to `output/optical_baseline_knn3/` are gitignored | [`event_display.py`](../src/utils/event_display.py) |
| [`optical_comparison.ipynb`](optical_comparison.ipynb) | Compares that optical + instance run with the charge-only runs: labeling, filter and event accuracy and the grouping adjusted Rand score on the test split, validation curves with last-10-epoch averages, the training-loss spike and node kill, and checks on the comparison (TensorBoard vs. saved-checkpoint scores, removing the light inputs). Reads the CSV files in [`output/optical_comparison/`](../output/README.md#optical_comparison), so it needs no GPU | [`optical_comparison.py`](../src/utils/optical_comparison.py) |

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
