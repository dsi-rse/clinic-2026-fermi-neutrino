# Output

Small, shareable work product: summary tables, the numbers behind a figure in
the final report, a sweep comparison you want to keep.

Large artifacts do not go here. Checkpoints, TensorBoard logs and inference
dumps belong under `$NUGRAPH_LOG` on the cluster's project storage
(`/net/spaces/clinic/fermi2526/logs/$USER/`), and `.gitignore` blocks the usual file
types anywhere in the repo.

Generated figures (`*.png`, `*.pdf`, `*.html`) are gitignored too — commit the
notebook or script that draws them, so they can be regenerated, rather than the
images themselves.

## Contents

Every file is named `<what>_<setting>.png`. `knn3` / `knn5` is the number of
nearest PMTs each PMT is connected to in the pmt–pmt graph; "optical_instance"
means the semantic, filter and instance decoders with the optical module. Epoch
numbers in the figures are 0-based, as in the Lightning progress bar.

### `training_curves/` — made by `scripts/plot_training_curves.py`

| File | What it shows |
|---|---|
| `knn3_optical_instance_validation_metrics.png` | Validation Semantic F1, Filter F1, Instance adjusted Rand, Filter precision and recall, once per epoch, for the `knn = 3` run. The curve joins the original run (epochs 0–29) with its restart from the epoch-29 checkpoint |
| `knn3_optical_instance_validation_losses.png` | Validation losses of the same run: total, semantic, filter and the instance-decoder terms |
| `knn3_optical_instance_training_losses.png` | Training losses of the same run: faint line = logged points, bold = 1-epoch rolling median; y-range clipped at the 99.5th percentile |
| `knn5_optical_instance_validation_metrics.png` | As above, for the `knn = 5` run (epochs 0–22 from its first run, 23–39 from a restart) |
| `knn5_optical_instance_validation_losses.png` | As above, for the `knn = 5` run |
| `knn5_optical_instance_training_losses.png` | As above, for the `knn = 5` run |

### `diverged_run/` — made by `scripts/plot_loss_spikes_diverged_run.py`

| File | What it shows |
|---|---|
| `knn3_diverged_run_training_loss_spikes.png` | Training loss (symlog axis) of the `knn = 3` run that diverged. Left: the original run, which crashed in epoch 33 after earlier spikes that recovered. Right: the restart from the epoch-32 checkpoint, which exploded again. TensorBoard logs only every 50 steps, so the largest spikes (red points) are read from the Slurm progress bar |

### `pmt_connectivity/` — pmt–pmt graph for one event

| File | What it shows |
|---|---|
| `pmt_pmt_knn3_event_r7023_sr514_e25707.png` | Event `r7023_sr514_e25707`: spacepoints, PMTs coloured by sumPE, and the pmt–pmt edges for `knn = 3` |
| `pmt_pmt_knn5_event_r7023_sr514_e25707.png` | Same event, `knn = 5` |
| `pmt_pmt_knn7_event_r7023_sr514_e25707.png` | Same event, `knn = 7` |

The figures are committed on purpose even though `*.png` is gitignored (added
with `git add -f`); the scripts regenerate the first two groups. Notebooks live
in [`../notebooks/`](../notebooks), not here.

## optical_knn7

Event displays drawn by `notebooks/optical_knn7_plot.ipynb` with the checkpoint
`epoch=39-step=248320.ckpt` (one panel per wire plane), in
[`optical_knn7/`](optical_knn7). They are an exception to the rule above: the
PDFs are gitignored and were added with `git add -f`, as examples of what the
notebook produces. Running the notebook regenerates them in the same folder:
select the events with the example-event cells (test indices 27 and 91), then
run the "Plot event displays" cell.

| File | Contents |
|---|---|
| `optical_knn7/r7018_sr412_e20612_filter_true.pdf` | True signal/background label of every hit of test event r7018_sr412_e20612 (test index 27) |
| `optical_knn7/r7018_sr412_e20612_filter_pred.pdf` | Predicted signal/background of every hit of the same event |
| `optical_knn7/r7018_sr412_e20612_semantic_true.pdf` | True semantic class of the same event, drawn with `filter='true'` |
| `optical_knn7/r7018_sr412_e20612_semantic_pred.pdf` | Predicted semantic class of the same event, drawn with `filter='pred'` (hits predicted as signal) |
| `optical_knn7/r7020_sr182_e9101_filter_true.pdf` | As above, for test event r7020_sr182_e9101 (test index 91) |
| `optical_knn7/r7020_sr182_e9101_filter_pred.pdf` | As above, for event r7020_sr182_e9101 |
| `optical_knn7/r7020_sr182_e9101_semantic_true.pdf` | As above, for event r7020_sr182_e9101 |
| `optical_knn7/r7020_sr182_e9101_semantic_pred.pdf` | As above, for event r7020_sr182_e9101 |

## optical_comparison

Small CSV files behind [`notebooks/optical_comparison.ipynb`](../notebooks/optical_comparison.ipynb),
which compares the optical + instance run (`knn = 3`) with the charge-only
runs. They are in [`optical_comparison/`](optical_comparison), so the notebook
runs without GPU access. Scores are on the test split unless a row says
otherwise; labeling, filter and event accuracy are fractions (0-1), and the
grouping score is the adjusted Rand index (0-1).

| File | What it contains |
|---|---|
| `optical_comparison/test_scores.csv` | One row per scored checkpoint file (11 rows, some runs have several epoch-39 files): owner, light on/off, neighbor setting K, number of input features, checkpoint path, and the test labeling accuracy and macro F1, filter accuracy and signal F1, event accuracy, and adjusted Rand score (over all hits and over labeled hits) |
| `optical_comparison/validation_curves.csv` | Validation labeling accuracy, filter F1 (signal class), event accuracy and adjusted Rand score after each epoch, for six runs: Charlie's charge-only and optical + instance runs, Mehwish's two runs, and Mia's charge-only and `knn = 7` runs (Tony's runs are not included) |
| `optical_comparison/training_loss.csv` | Training loss against step for the optical + instance run, with a flag for the segment that was discarded after the loss spike and node kill |
| `optical_comparison/test_score_agreement.csv` | For two runs (ours and Tony's `h200` run), the end-of-training test labeling accuracy from TensorBoard next to Lightning's own test and our scoring script on the saved checkpoint. For both runs the TensorBoard value differs from the saved checkpoint's; the cause is unknown |
| `optical_comparison/light_ablation.csv` | Labeling accuracy (%) of light-trained checkpoints on 40 test batches, normally, with the light inputs set to zero, and with the optical branch skipped |

**Where they come from.** The CSV files were collected from checkpoints,
TensorBoard logs, Slurm logs and evaluation JSON files under
`/net/spaces/clinic/fermi2526/logs/`, by a script that is not in this
repository (`/net/spaces/clinic/fermi2526/logs/charlieyang/week8-2026-11-30/notebook_data/build_optical_data.py`).
The notebook only reads them. Regenerating them needs the cluster logs and the
GPU evaluation jobs; they were not re-run for this documentation change.

The event displays that `notebooks/optical_baseline_knn3_event_displays.ipynb`
writes (PNG, in `output/optical_baseline_knn3/`) are gitignored. Running the
notebook regenerates them; its saved outputs show the same figures.
