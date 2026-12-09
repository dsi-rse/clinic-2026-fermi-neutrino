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
