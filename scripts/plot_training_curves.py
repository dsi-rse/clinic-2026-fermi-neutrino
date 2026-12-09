r"""Plot the full trajectory of a 40-epoch optical + instance run.

Stitches the original run (``<base>/main``) and its continuation
(``<base>/<cont>``) into one lineage and writes three figures:
  1. validation metrics   (F1 / adjusted Rand, once per epoch)
  2. validation losses    (once per epoch)
  3. training losses      (faint = raw logged points, bold = 1-epoch rolling median)

Files written to --out are named <prefix>_validation_metrics.png,
<prefix>_validation_losses.png and <prefix>_training_losses.png.

Usage (knn = 3, the defaults):
    python -I scripts/plot_training_curves.py
Usage (knn = 5):
    python -I scripts/plot_training_curves.py --base <logs>/train-40ep-knn5 \\
        --cont resume22 --prefix knn5_optical_instance \\
        --label "optical + instance, knn=5, 40 epochs (first 23 from main, last 17 from resume22)"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

plt.switch_backend("Agg")

BASE = "/net/spaces/clinic/fermi2526/logs/tonydai/train-40ep-h200"
TOTAL_EPOCHS = 40
# palette: series 1 blue, text tokens, recessive grid
BLUE, SURFACE, INK, INK2, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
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

Scalars = dict[str, tuple[np.ndarray, np.ndarray]]


def load(run_dir: Path) -> Scalars:
    """Read every scalar tag of a run as ``tag -> (steps, values)``.

    Duplicates of a step keep the latest wall-clock record.
    """
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        events = sorted(ea.Scalars(tag), key=lambda e: e.wall_time)
        by_step = {e.step: e.value for e in events}
        steps = np.array(sorted(by_step))
        out[tag] = (steps, np.array([by_step[k] for k in steps]))
    return out


def stitch(
    main: Scalars, cont: Scalars, cut: int, tag: str
) -> tuple[np.ndarray, np.ndarray]:
    """Join one tag: the original run before ``cut``, the continuation after."""
    empty = (np.array([]), np.array([]))
    s1, v1 = main.get(tag, empty)
    s2, v2 = cont.get(tag, empty)
    keep = s1 < cut
    return np.concatenate([s1[keep], s2]), np.concatenate([v1[keep], v2])


def panel(
    ax: Axes,
    steps: np.ndarray,
    values: np.ndarray,
    steps_per_epoch: int,
    title: str,
    kind: str,
) -> None:
    """Draw one metric (``kind="val"``) or loss (``kind="train"``) against epoch."""
    x = steps / steps_per_epoch
    if kind == "val":
        ax.plot(x, values, color=BLUE, lw=2, marker="o", ms=4, mec=SURFACE, mew=1)
    else:
        ax.plot(x, values, color=BLUE, lw=0.6, alpha=0.25)
        window = max(
            1, int(steps_per_epoch / np.median(np.diff(steps)))
        )  # logged points per epoch
        if len(values) > window:
            # rolling median: one huge outlier batch must not look like a whole bad epoch
            median = np.array(
                [
                    np.median(values[i - window + 1 : i + 1])
                    for i in range(window - 1, len(values))
                ]
            )
            ax.plot(x[window - 1 :], median, color=BLUE, lw=2)
        lo, hi = np.percentile(
            values, [0.5, 99.5]
        )  # keep rare spikes from flattening the plot
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_xlim(0, TOTAL_EPOCHS + 1)


def figure(
    panels: list[tuple[str, str]],
    data: dict[str, tuple[np.ndarray, np.ndarray]],
    steps_per_epoch: int,
    kind: str,
    suptitle: str,
    path: Path,
    ncols: int,
    note: str | None = None,
) -> None:
    """Draw a grid of panels, one per ``(tag, title)``, and save it to ``path``."""
    nrows = -(-len(panels) // ncols)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols + 0.4, 2.7 * nrows + 0.6)
    )
    axs = np.atleast_1d(axs).ravel()
    for ax, (tag, title) in zip(axs, panels):
        panel(ax, *data[tag], steps_per_epoch, title, kind)
    for ax in axs[len(panels) :]:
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


def main() -> None:
    """Stitch the two segments of the run and write the three figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument(
        "--cont", default="resume29", help="continuation run dir under --base"
    )
    ap.add_argument(
        "--label", default=None, help="text after 'Validation metrics:' etc."
    )
    ap.add_argument(
        "--prefix",
        default="knn3_optical_instance",
        help="file-name prefix of the three figures",
    )
    ap.add_argument("--out", default="output/training_curves")
    ap.add_argument("--steps-per-epoch", type=int, default=6208)
    a = ap.parse_args()
    spe = a.steps_per_epoch
    base = Path(a.base)

    main_run, cont = load(base / "main"), load(base / a.cont)
    # the continuation supersedes everything at or after its first logged step
    cut = int(min(cont["loss/train"][0].min(), cont["loss/val"][0].min()))
    print(f"stitching: main for step < {cut} (epoch {cut / spe:.2f}), {a.cont} after")
    first = round(cut / spe)
    label = a.label or (
        f"optical + instance, {TOTAL_EPOCHS} epochs (first {first} from main, "
        f"last {TOTAL_EPOCHS - first} from {a.cont})"
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def get(panels: list[tuple[str, str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {tag: stitch(main_run, cont, cut, tag) for tag, _ in panels}

    metrics = [
        ("semantic/f1-val", "Semantic F1"),
        ("filter/f1-val", "Filter F1"),
        ("instance/adjusted-rand-val", "Instance adjusted Rand"),
        ("filter/precision-val", "Filter precision"),
        ("filter/recall-val", "Filter recall"),
    ]
    figure(
        metrics,
        get(metrics),
        spe,
        "val",
        f"Validation metrics: {label}",
        out / f"{a.prefix}_validation_metrics.png",
        3,
    )

    val_losses = [
        ("loss/val", "Total loss"),
        ("semantic/loss-val", "Semantic loss"),
        ("filter/loss-val", "Filter loss"),
        ("instance/loss-val", "Instance loss"),
        ("instance/bkg-loss-val", "Instance background loss"),
        ("instance/potential-loss-val", "Instance potential loss"),
        ("instance/particle-loss-val", "Instance particle loss"),
    ]
    figure(
        val_losses,
        get(val_losses),
        spe,
        "val",
        f"Validation losses: {label}",
        out / f"{a.prefix}_validation_losses.png",
        4,
    )

    train_losses = [
        (tag.replace("-val", "-train").replace("loss/val", "loss/train"), title)
        for tag, title in val_losses
    ]
    figure(
        train_losses,
        get(train_losses),
        spe,
        "train",
        f"Training losses: {label}",
        out / f"{a.prefix}_training_losses.png",
        4,
        note="faint: logged points; bold: 1-epoch rolling median; y-range clipped at the 99.5th percentile",
    )


if __name__ == "__main__":
    main()
