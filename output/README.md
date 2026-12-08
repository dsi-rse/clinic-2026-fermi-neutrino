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

## What is here

- `plots/`, `plots-knn5/`: validation metrics and loss curves of the 40-epoch
  optical + instance runs (knn = 3 and knn = 5), drawn by `scripts/plot_run.py`.
- `plots-failed/`: training-loss spikes of the knn = 3 run that diverged, drawn by
  `scripts/plot_failed_run.py`.
- `connectivity-knn/`: PMT–PMT graph for one event with knn = 3, 5 and 7.
- `plot-epochs30/`, `plot-test-training/`, `evaluate-epochs30.ipynb`: notebooks
  described in the top-level [README](../README.md#analysis-notebooks).

The figures in `plots*/` and `connectivity-knn/` are committed on purpose, even
though `*.png` is gitignored (added with `git add -f`); the scripts above
regenerate the `plots*/` ones.
