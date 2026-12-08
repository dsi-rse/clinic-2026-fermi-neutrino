# Clinic 2026 Fermi Neutrino

Optimizing a Graph Neural Network (GNN) for neutrino event reconstruction —
University of Chicago Data Science Clinic, Autumn 2026, with Fermi National
Accelerator Laboratory.

## Team

| Role | Name | Email |
|---|---|---|
| Mentor | Giuseppe Cerati (Fermilab, Scientific Computing Division) | |
| Faculty mentor / TA | | |
| Student | | |
| Student | | |
| Student | | |
| Student | | |

## Project Background

Fermilab's neutrino detectors reconstruct a neutrino interaction by tracking the
particles it produces as 3D tracks in a **Liquid Argon Time Projection Chamber**
(LArTPC). But the LArTPC is not the only detector watching the interaction:
**photomultiplier tubes** (PMTs) see the prompt flash of scintillation light
from the same event, on a completely different timescale and with completely
different information content.

[NuGraph](https://github.com/nugraph/nugraph) reconstructs these events with a
graph neural network — a generalisation of 2D image recognition to detectors
whose elements have arbitrary interrelationships. It represents an event as a
heterogeneous graph of wire hits, 3D spacepoints, PMT pulses and optical
flashes, and passes messages between them.

## Project Goals

Improve the measurement by getting more out of the non-LArTPC subdetectors.
Concretely:

1. **Hyperparameter tuning** of the existing network, using the DSI cluster to
   run many GPU jobs.
2. **Evaluating network configurations that improve information flow between the
   LArTPC and the other detectors** — the cross-detector message passing in
   NuGraph's optical module.
3. **Assessing performance at local (node) and global (graph) levels**: per-hit
   predictions like particle type and background rejection, versus
   whole-interaction predictions like event class and vertex position.

Work uses a large sample of **MicroBooNE open data**. If the study succeeds the
results may be published, with contributing students as co-authors.

## Start here

1. [`docs/onboarding.md`](docs/onboarding.md) — accounts, clone, environment,
   first job. **Read this first.**
2. [`docs/nugraph-orientation.md`](docs/nugraph-orientation.md) — which file
   does what in NuGraph, and the questions to take to your mentor.
3. [`docs/cluster.md`](docs/cluster.md) — the DSI cluster: nodes, partitions,
   where data goes, and what not to commit.
4. [`slurm/README.md`](slurm/README.md) — submitting single runs and sweeps.

## Usage

```bash
git clone --recurse-submodules https://github.com/dsi-rse/clinic-2026-fermi-neutrino.git
cd clinic-2026-fermi-neutrino
make env          # build the conda environment (on the cluster; takes a while)
source env.sh     # in every new shell
make smoke        # submit a two-minute training job to the dev queue
```

`make help` lists the rest. There is no Docker in this project: the work needs
cluster GPUs and a conda-provided CUDA and MPI stack, so conda on the cluster is
the only environment.

### NuGraph is a submodule

`external/nugraph` is [dsi-rse/NuGraph](https://github.com/dsi-rse/NuGraph), our
fork of [nugraph/nugraph](https://github.com/nugraph/nugraph), on the
`clinic-2026` branch. **Your changes to the network go there**, committed and
pushed from inside that directory, and pull-requested against `clinic-2026`.
This repo records which commit of the fork you are using. See the "Working on
NuGraph itself" section of [`docs/onboarding.md`](docs/onboarding.md) — getting
this wrong is the most common way to lose a day's work.

`env.sh` puts the submodule ahead of any installed copy on `PYTHONPATH`, so
your edits take effect with no reinstall.

## Analysis notebooks

Run notebooks on a compute node (`./slurm/interactive.sh`, then `source env.sh`)
with the `NuGraph (shared env)` kernel. See [`notebooks/README.md`](notebooks/README.md)
for general conventions.

| Notebook | What it does |
|---|---|
| [`notebooks/plot (Tony).ipynb`](notebooks/plot%20(Tony).ipynb) | Event displays (true / predicted semantic labels) and the PMT–spacepoint connectivity plot for one test event |
| [`output/plot-epochs30/`](output/plot-epochs30), [`output/plot-test-training/`](output/plot-test-training) | The same plot notebook bound to two specific checkpoints (30-epoch test run, 4-epoch test run) |
| [`output/evaluate-epochs30.ipynb`](output/evaluate-epochs30.ipynb) | Per-hit efficiency / purity, ROC and confusion matrices from an inference dump written by `slurm/test.sbatch` (set `INFER_H5` to use another dump) |
| [`notebooks/plot-vihaan-pmt-pmt.ipynb`](notebooks/plot-vihaan-pmt-pmt.ipynb) | Variant of the plot notebook for the PMT–PMT connectivity |

### Using `plot (Tony).ipynb`

1. **Checkpoint.** Point the "Configure network" cell at a trained model, either
   by editing `DEFAULT_CKPT` or by exporting `NUGRAPH_CKPT=/path/to/epoch=N-step=M.ckpt`
   before starting the kernel. Without a checkpoint the notebook still draws the
   ground-truth plots, but not predictions.
2. **Step through events.** The "Retrieve the next graph" cell takes the next
   graph from the test split each time it is run. Re-run the plotting cells to
   redraw. The "Select example events" cells jump to fixed events from the NuGraph2 paper.
3. **PMT connectivity.** The `SHOW_*` flags in the connectivity cell switch
   spacepoints, PMTs, pmt–pmt edges and pmt–spacepoint edges on and off. The dataset
   stores pmt–pmt edges built with `knn = 3`; with `REBUILD_PMT_PMT = True` they are
   rebuilt with `PMT_PMT_KNN` (set to **5** here) so the plot matches the knn = 5
   training run. This changes only the plot, not the model. The cached figure is
   event `r7023_sr514_e25707` with knn = 5.
4. **Saving.** The save cells write HTML / PNG / PDF to `plots/evd/`; create that
   directory first.

## Results so far

All runs: NuGraph3 on MicroBooNE open data, fixed learning rate
(`--no-lr-scheduler`), 40 epochs. Each setting was trained **once** (one seed). The
knn = 5 run differs from the knn = 3 optical + instance run only in the pmt–pmt
graph (`knn = min(5, n_pmt - 1)` in `transform.py` of the NuGraph submodule; the
other runs use 3).

**Validation, epoch 40** (mean of the last 5 epochs in brackets):

| Run | Semantic F1 | Filter F1 | Instance adj. Rand |
|---|---|---|---|
| Baseline (TPC only) | 0.8966 (0.8958) | 0.9734 | 0.7205 (0.7158) |
| Optical, no instance (knn = 3) | 0.8714 (0.8833) | 0.9751 | n/a |
| Optical + instance (knn = 3) | 0.8918 (0.9001) | 0.9780 | 0.7535 (0.7491) |
| Optical + instance (knn = 5) | 0.9096 (0.9030) | 0.9766 | 0.7318 (0.7223) |

**Test set** (evaluated once after training; not run for knn = 5):

| Run | Semantic F1 | Filter F1 | Instance adj. Rand |
|---|---|---|---|
| Baseline (TPC only) | 0.8965 | 0.9735 | 0.7194 |
| Optical, no instance (knn = 3) | 0.8705 | 0.9750 | n/a |
| Optical + instance (knn = 3) | 0.8920 | 0.9779 | 0.7514 |

Caveats:

- The epoch-to-epoch spread of the validation Semantic F1 is about ±0.005 to
  ±0.008, so differences of that size between runs are not significant.
- The optical-without-instance run may have used an older `optical.py` that drops
  `ophit` nodes without a PMT connection; its input graphs would then differ from
  the other runs. Not verified.
- The optical + instance (knn = 3) curve is stitched from two segments: the
  original run (epochs 0–29) and a restart from its epoch-29 checkpoint
  (`resume29`). The original run diverged in epoch 33.
- The knn = 5 curve is stitched from `main` (epochs 0–22) and `resume22`
  (epochs 23–39) after a Slurm launch failure.
- Semantic precision, recall and F1 are identical (micro-averaged).

### Figures

Regenerate with `python scripts/plot_run.py` (knn = 3) and
`python scripts/plot_run.py --base <logs>/train-40ep-knn5 --cont resume22 --out output/plots-knn5 --label "..."` (knn = 5).
Epoch numbers are 0-based, as in the Lightning progress bar.

Validation metrics, optical + instance, knn = 3 (`output/plots/`):

![Validation metrics, knn=3](output/plots/val_metrics.png)

Validation metrics, optical + instance, knn = 5 (`output/plots-knn5/`):

![Validation metrics, knn=5](output/plots-knn5/val_metrics.png)

The validation and training loss figures are alongside:
[`val_losses.png`](output/plots/val_losses.png),
[`train_losses.png`](output/plots/train_losses.png) (knn = 3) and
[`val_losses.png`](output/plots-knn5/val_losses.png),
[`train_losses.png`](output/plots-knn5/train_losses.png) (knn = 5).

**Training instability.** The knn = 3 optical + instance run had loss spikes
that recovered (around epochs 14, 24, 29), then a spike of 1.8e10 in epoch 33
that crashed it. Restarting from the epoch-32 checkpoint blew up again, and the
loss stayed at about 3 afterwards. The knn = 5 run had no spike above 1000. One
run per setting is too little to say whether knn matters for stability.
Drawn by `scripts/plot_failed_run.py`; red points are read from the Slurm
progress bar because TensorBoard logs only every 50 steps.

![Loss spikes of the knn=3 run](output/plots-failed/loss_spikes.png)

**PMT–PMT connectivity** for event `r7023_sr514_e25707`, `knn` = 3, 5 and 7
(`output/connectivity-knn/`):

| knn = 3 | knn = 5 | knn = 7 |
|---|---|---|
| ![knn 3](output/connectivity-knn/pmt_pmt_knn3_r7023_sr514_e25707.png) | ![knn 5](output/connectivity-knn/pmt_pmt_knn5_r7023_sr514_e25707.png) | ![knn 7](output/connectivity-knn/pmt_pmt_knn7_r7023_sr514_e25707.png) |

## Repository Structure

| Path | Contents |
|---|---|
| `env.sh` | Cluster paths and conda activation. **The one place these are written down** |
| `external/nugraph/` | The NuGraph + pynuml submodule — upstream code, our fork |
| `slurm/` | Batch scripts: single runs, job-array sweeps, inference, interactive shells |
| `config/sweeps/` | Sweep definitions — one set of `train.py` flags per line |
| `src/utils/` | Our Python glue: path settings, loading run metrics for comparison |
| `notebooks/` | Exploratory and analysis notebooks |
| `data/` | **Notes on the data, not the data.** The dataset lives on the cluster |
| `output/` | Small, shareable work product |
| `docs/` | Onboarding, cluster reference, NuGraph orientation |
| `tests/` | Tests for our glue code (the GPU stack is not exercised in CI) |
| `logs/` | SLURM job output (gitignored) |

## Style

We use [`ruff`](https://docs.astral.sh/ruff/) to enforce style standards, run
before each commit via [`pre-commit`](https://pre-commit.com/). `make env`
installs the hook; `make lint` runs it over everything.
`external/nugraph` is excluded — it is upstream code with its own conventions,
and reformatting it would turn every merge from upstream into a conflict.

## Reference

- NuGraph2 paper: [arXiv:2403.11872](https://arxiv.org/abs/2403.11872)
- [NuGraph documentation](https://nugraph.readthedocs.io/) ·
  [pynuml documentation](https://pynuml.readthedocs.io/)
- [MicroBooNE](https://microboone.fnal.gov/) ·
  [MicroBooNE open data](https://microboone.fnal.gov/documents-publications/public-datasets/)
- Clinic: [Slurm tutorial](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/slurm.md) ·
  [coding standards](https://github.com/dsi-clinic/the-clinic/blob/main/coding-standards/coding-standards.md)
- Data and code policy: [`DataPolicy.md`](DataPolicy.md)
