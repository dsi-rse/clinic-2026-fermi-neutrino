"""Where the knn=3 optical + instance run went wrong.

Left : the original run (train-40ep-h200/main), crashed in epoch 33.
Right: the attempt to resume it from the epoch-32 checkpoint (resume32), which blew up again.

TensorBoard logs the training loss only every 50 steps, so the largest spikes are
missing from it.  The Slurm logs print the loss at every step in the progress bar,
so any value with |loss| > --thresh is recovered from there and drawn as a red marker.

Usage:  python -I scripts/plot_loss_spikes_diverged_run.py [--out output/diverged_run]
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

plt.switch_backend("Agg")

SPE = 6208  # training steps per epoch
BLUE, RED, SURFACE, INK, INK2, GRID = (
    "#2a78d6",
    "#d03a2f",
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#e6e5e1",
)
SAME_SPIKE = 0.05  # spikes closer than this many epochs share one label
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)

BAR = re.compile(rf"Epoch (\d+):.*?\| *(\d+)/{SPE} .*?loss/train=([-0-9.e+]+)")


def tb_loss(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the logged training loss of a run as ``(epoch, value)``."""
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    by_step = {
        e.step: e.value
        for e in sorted(ea.Scalars("loss/train"), key=lambda e: e.wall_time)
    }
    steps = np.array(sorted(by_step))
    return steps / SPE, np.array([by_step[k] for k in steps])


def bar_spikes(log: Path, thresh: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(epoch, loss)`` for every distinct progress-bar value above ``thresh``."""
    seen = {}
    with log.open(errors="replace") as f:
        for chunk in f:
            for line in chunk.split("\r"):
                m = BAR.search(line)
                if not m:
                    continue
                try:
                    value = float(m.group(3))
                except ValueError:
                    continue
                if abs(value) > thresh:
                    seen[(int(m.group(1)), int(m.group(2)))] = value
    keys = sorted(seen)
    return np.array([e + n / SPE for e, n in keys]), np.array([seen[k] for k in keys])


def panel(
    ax: Axes,
    run_dir: Path,
    log: Path,
    thresh: float,
    title: str,
    xlim: tuple[float, float],
) -> None:
    """Draw one run: logged loss in blue, recovered spikes as labelled red points."""
    x, y = tb_loss(run_dir)
    ax.plot(x, y, color=BLUE, lw=0.6, alpha=0.6)
    sx, sy = bar_spikes(log, thresh)
    if len(sx):
        ax.plot(sx, sy, "o", color=RED, ms=5, mec=SURFACE, mew=1, ls="none")
        # one label per distinct spike (cluster of consecutive steps), at its largest value
        order = np.argsort(sx)
        sx, sy = sx[order], sy[order]
        for group in np.split(
            np.arange(len(sx)), np.where(np.diff(sx) > SAME_SPIKE)[0] + 1
        ):
            i = group[np.argmax(np.abs(sy[group]))]
            ax.annotate(
                f"{sy[i]:.2g}",
                (sx[i], sy[i]),
                textcoords="offset points",
                xytext=(0, 7),
                ha="left" if sx[i] < 1 else "center",
                fontsize=8,
                color=INK2,
            )
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (symlog)")
    ax.set_xlim(*xlim)


def main() -> None:
    """Draw the two panels and save the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base", default="/net/spaces/clinic/fermi2526/logs/tonydai/train-40ep-h200"
    )
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="output/diverged_run")
    ap.add_argument("--thresh", type=float, default=100.0)
    a = ap.parse_args()
    base, logs = Path(a.base), Path(a.logs)

    fig, axs = plt.subplots(
        1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [2, 1.2]}
    )
    panel(
        axs[0],
        base / "main",
        logs / "slurm-nugraph-40ep-h200-2346494.out",
        a.thresh,
        "Original run: crashed in epoch 33",
        (0, 34.5),
    )
    panel(
        axs[1],
        base / "resume32",
        logs / "slurm-nugraph-40ep-resume32-2353497.out",
        a.thresh,
        "Resumed at epoch 33: exploded again",
        (32.8, 36),
    )
    fig.suptitle(
        "Training loss of the optical + instance run (knn=3), symlog axis",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.925,
        f"blue: logged every 50 steps (TensorBoard); red: per-step values with "
        f"|loss| > {a.thresh:g} recovered from the Slurm progress bar",
        ha="left",
        va="top",
        fontsize=8.5,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "knn3_diverged_run_training_loss_spikes.png"
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
