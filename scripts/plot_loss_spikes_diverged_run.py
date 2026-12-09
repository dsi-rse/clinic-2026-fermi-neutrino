"""Where the knn=3 optical+instance run went wrong.

Left : the original run (train-40ep-h200/main), crashed in epoch 33.
Right: the attempt to resume it from the epoch-32 checkpoint (resume32), which blew up again.

TensorBoard logs the training loss only every 50 steps, so the largest spikes are
missing from it.  The Slurm logs print the loss at every step in the progress bar,
so any value with |loss| > THRESH is recovered from there and drawn as a red marker.

Usage:  python -I scripts/plot_loss_spikes_diverged_run.py [--out output/diverged_run]
"""
import argparse, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/net/spaces/clinic/fermi2526/logs/tonydai/train-40ep-h200")
ap.add_argument("--logs", default="logs")
ap.add_argument("--out", default="output/diverged_run")
ap.add_argument("--thresh", type=float, default=100.0)
a = ap.parse_args()
SPE = 6208

BLUE, RED, SURFACE, INK, INK2, GRID = "#2a78d6", "#d03a2f", "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def tb(run):
    ea = EventAccumulator(os.path.join(a.base, run), size_guidance={"scalars": 0})
    ea.Reload()
    d = {e.step: e.value for e in sorted(ea.Scalars("loss/train"), key=lambda e: e.wall_time)}
    s = np.array(sorted(d))
    return s / SPE, np.array([d[k] for k in s])


BAR = re.compile(r"Epoch (\d+):.*?\| *(\d+)/%d .*?loss/train=([-0-9.e+]+)" % SPE)


def bar_spikes(log):
    """(epoch_float, loss) for every distinct progress-bar value with |loss| > thresh."""
    seen = {}
    with open(os.path.join(a.logs, log), errors="replace") as f:
        for chunk in f:
            for line in chunk.split("\r"):
                m = BAR.search(line)
                if not m:
                    continue
                try:
                    v = float(m.group(3))
                except ValueError:
                    continue
                if abs(v) > a.thresh:
                    seen[(int(m.group(1)), int(m.group(2)))] = v
    k = sorted(seen)
    return np.array([e + n / SPE for e, n in k]), np.array([seen[x] for x in k])


def panel(ax, run, log, title, xlim):
    x, y = tb(run)
    ax.plot(x, y, color=BLUE, lw=0.6, alpha=0.6)
    sx, sy = bar_spikes(log)
    if len(sx):
        ax.plot(sx, sy, "o", color=RED, ms=5, mec=SURFACE, mew=1, ls="none")
        # one label per distinct spike (cluster of consecutive steps), at its largest value
        order = np.argsort(sx)
        sx, sy = sx[order], sy[order]
        groups = np.split(np.arange(len(sx)), np.where(np.diff(sx) > 0.05)[0] + 1)
        for g in groups:
            i = g[np.argmax(np.abs(sy[g]))]
            ax.annotate("%.2g" % sy[i], (sx[i], sy[i]), textcoords="offset points", xytext=(0, 7),
                        ha="left" if sx[i] < 1 else "center", fontsize=8, color=INK2)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (symlog)")
    ax.set_xlim(*xlim)
    return sx, sy


os.makedirs(a.out, exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [2, 1.2]})
panel(axs[0], "main", "slurm-nugraph-40ep-h200-2346494.out", "Original run: crashed in epoch 33", (0, 34.5))
panel(axs[1], "resume32", "slurm-nugraph-40ep-resume32-2353497.out", "Resumed at epoch 33: exploded again", (32.8, 36))
fig.suptitle("Training loss of the optical + instance run (knn=3), symlog axis", x=0.01, ha="left",
             fontsize=11, fontweight="bold")
fig.text(0.01, 0.925, "blue: logged every 50 steps (TensorBoard); red: per-step values with |loss| > %g "
         "recovered from the Slurm progress bar" % a.thresh, ha="left", va="top", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.89))
path = os.path.join(a.out, "knn3_diverged_run_training_loss_spikes.png")
fig.savefig(path, dpi=150)
print("wrote", path)
