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

## Example displays of the optical k = 7 notebook

Event displays drawn by `notebooks/optical_knn7_plot.ipynb`. They are an exception to the rule above: the PDFs are gitignored and were added with `git add -f`, as examples of what the notebook produces. Running the notebook regenerates them: select the events with the example-event cells, then run the "Plot event displays" cell.

| File | Contents |
|---|---|
| `r7018_sr412_e20612_filter_true.pdf` | True signal/background label of every hit of test event r7018_sr412_e20612 (test index 27) |
| `r7018_sr412_e20612_filter_pred.pdf` | Predicted signal/background of every hit of the same event |
| `r7018_sr412_e20612_semantic_true.pdf` | True semantic class of the same event, drawn with `filter='true'` |
| `r7018_sr412_e20612_semantic_pred.pdf` | Predicted semantic class of the same event, drawn with `filter='pred'` (hits predicted as signal) |
| `r7020_sr182_e9101_filter_true.pdf` | As above, for test event r7020_sr182_e9101 (test index 91) |
| `r7020_sr182_e9101_filter_pred.pdf` | As above, for event r7020_sr182_e9101 |
| `r7020_sr182_e9101_semantic_true.pdf` | As above, for event r7020_sr182_e9101 |
| `r7020_sr182_e9101_semantic_pred.pdf` | As above, for event r7020_sr182_e9101 |