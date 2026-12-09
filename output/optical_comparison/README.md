# optical_comparison data

Small CSV files behind `notebooks/optical_comparison.ipynb`, so the notebook
runs without GPU access.

| File | Contents |
|---|---|
| `test_scores.csv` | Test-split scores of every scored checkpoint file (labeling, filter, event accuracy; grouping adjusted Rand) |
| `validation_curves.csv` | Validation score per epoch for each run |
| `training_loss.csv` | Training loss of the optical + instance run, including the discarded spiking segment |
| `test_score_agreement.csv` | TensorBoard end-of-training test score vs. Lightning's test and our script on the saved checkpoint |
| `light_ablation.csv` | Labeling accuracy with the light inputs zeroed or the optical branch skipped (40 test batches) |

They were collected from checkpoints, TensorBoard logs, Slurm logs and
evaluation JSON files under `/net/spaces/clinic/fermi2526/logs/`. The
collection script is not in this repository; it is at
`/net/spaces/clinic/fermi2526/logs/charlieyang/week8-2026-11-30/notebook_data/build_optical_data.py`.
