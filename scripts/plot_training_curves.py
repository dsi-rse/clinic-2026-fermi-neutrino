"""Plot the full trajectory of the optical+instance 40-epoch run.

Stitches the crashed run (train-40ep-h200/main) and its continuation
(train-40ep-h200/resume29) into one lineage and writes three figures:
  1. validation metrics   (F1 / adjusted Rand, once per epoch)
  2. validation losses    (once per epoch)
  3. training losses      (faint = raw logged points, bold = 1-epoch rolling median)

Files written to --out are named <prefix>_validation_metrics.png,
<prefix>_validation_losses.png and <prefix>_training_losses.png.

Usage (knn = 3, the defaults):
    python -I scripts/plot_training_curves.py
Usage (knn = 5):
    python -I scripts/plot_training_curves.py --base <logs>/train-40ep-knn5 \
        --cont resume22 --prefix knn5_optical_instance \
        --label "optical + instance, knn=5, 40 epochs (first 23 from main, last 17 from resume22)"
"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/net/spaces/clinic/fermi2526/logs/tonydai/train-40ep-h200")
ap.add_argument("--cont", default="resume29", help="continuation run dir under --base")
ap.add_argument("--label", default=None, help="text after 'Validation metrics:' etc.")
ap.add_argument("--prefix", default="knn3_optical_instance", help="file-name prefix of the three figures")
ap.add_argument("--out", default="output/training_curves")
ap.add_argument("--steps-per-epoch", type=int, default=6208)
a = ap.parse_args()
SPE = a.steps_per_epoch

# palette (reference instance, light mode): series 1 blue, text tokens, recessive grid
BLUE, SURFACE, INK, INK2, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(run):
    """tag -> (steps, values); duplicates of a step keep the latest wall-clock record."""
    ea = EventAccumulator(os.path.join(a.base, run), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        ev = sorted(ea.Scalars(tag), key=lambda e: e.wall_time)
        d = {e.step: e.value for e in ev}
        s = np.array(sorted(d))
        out[tag] = (s, np.array([d[k] for k in s]))
    return out


main, cont = load("main"), load(a.cont)
# resume29 supersedes everything at or after its first logged step
cut = min(cont["loss/train"][0].min(), cont["loss/val"][0].min())
print("stitching: main for step <", cut, "(epoch %.2f), %s after" % (cut / SPE, a.cont))


def series(tag):
    s1, v1 = main.get(tag, (np.array([]), np.array([])))
    s2, v2 = cont.get(tag, (np.array([]), np.array([])))
    k = s1 < cut
    return np.concatenate([s1[k], s2]), np.concatenate([v1[k], v2])


def panel(ax, tag, title, kind):
    s, v = series(tag)
    x = s / SPE
    if kind == "val":
        ax.plot(x, v, color=BLUE, lw=2, marker="o", ms=4, mec=SURFACE, mew=1)
    else:
        ax.plot(x, v, color=BLUE, lw=0.6, alpha=0.25)
        w = max(1, int(SPE / np.median(np.diff(s))))      # logged points per epoch
        if len(v) > w:
            # rolling median: one huge outlier batch must not look like a whole bad epoch
            m = np.array([np.median(v[i - w + 1:i + 1]) for i in range(w - 1, len(v))])
            ax.plot(x[w - 1:], m, color=BLUE, lw=2)
        lo, hi = np.percentile(v, [0.5, 99.5])            # keep rare spikes from flattening the plot
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_xlim(0, 41)


def figure(panels, kind, suptitle, path, ncols, note=None):
    nrows = -(-len(panels) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.4 * ncols + 0.4, 2.7 * nrows + 0.6))
    axs = np.atleast_1d(axs).ravel()
    for ax, (tag, title) in zip(axs, panels):
        panel(ax, tag, title, kind)
    for ax in axs[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, fontweight="bold")
    top = 0.95
    if note:
        fig.text(0.01, 0.925, note, ha="left", va="top", fontsize=8.5, color=INK2)
        top = 0.90
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


os.makedirs(a.out, exist_ok=True)
first = int(round(cut / SPE))
RUN = a.label or f"optical + instance, 40 epochs (first {first} from main, last {40 - first} from {a.cont})"

figure([("semantic/f1-val", "Semantic F1"), ("filter/f1-val", "Filter F1"),
        ("instance/adjusted-rand-val", "Instance adjusted Rand"),
        ("filter/precision-val", "Filter precision"), ("filter/recall-val", "Filter recall")],
       "val", f"Validation metrics: {RUN}", f"{a.out}/{a.prefix}_validation_metrics.png", 3)

figure([("loss/val", "Total loss"), ("semantic/loss-val", "Semantic loss"),
        ("filter/loss-val", "Filter loss"), ("instance/loss-val", "Instance loss"),
        ("instance/bkg-loss-val", "Instance background loss"),
        ("instance/potential-loss-val", "Instance potential loss"),
        ("instance/particle-loss-val", "Instance particle loss")],
       "val", f"Validation losses: {RUN}", f"{a.out}/{a.prefix}_validation_losses.png", 4)

figure([("loss/train", "Total loss"), ("semantic/loss-train", "Semantic loss"),
        ("filter/loss-train", "Filter loss"), ("instance/loss-train", "Instance loss"),
        ("instance/bkg-loss-train", "Instance background loss"),
        ("instance/potential-loss-train", "Instance potential loss"),
        ("instance/particle-loss-train", "Instance particle loss")],
       "train", f"Training losses: {RUN}",
       f"{a.out}/{a.prefix}_training_losses.png", 4,
       note="faint: logged points; bold: 1-epoch rolling median; y-range clipped at the 99.5th percentile")
