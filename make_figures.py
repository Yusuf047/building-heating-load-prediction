"""Draw the README figures from the saved report tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "legend.frameon": False, "savefig.dpi": 160,
    "xtick.major.size": 0, "ytick.major.size": 0, "text.parse_math": False,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def generalisation():
    known = pd.read_csv(REPORTS / "test_metrics_random_split.csv")
    known["model"] = known["model"].str.replace(r" \(.*\)", "", regex=True)
    new = pd.read_csv(REPORTS / "test_metrics_unseen_shapes.csv")
    t = known.merge(new, on="model", suffixes=("_known", "_new")).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for offset, column, colour, label in ((0.2, "RMSE_known", BLUE, "Shapes seen in training (random split)"),
                                          (-0.2, "RMSE_new", ORANGE, "Shapes never seen in training")):
        ax.barh(t.index + offset, t[column], height=0.36, color=colour, label=label)
        for i, v in enumerate(t[column]):
            ax.text(v + 0.12, i + offset, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(t.index, t["model"])
    ax.set(title="Error (RMSE) on familiar and unfamiliar building shapes", xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.16), ncols=2)
    save(fig, "generalisation.png")


def predictions():
    t = pd.read_csv(REPORTS / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(5.4, 5))
    lim = (5, 45)
    ax.plot(lim, lim, color=INK, lw=1)
    ax.scatter(t["heating_load"], t["predicted"], s=26, color=BLUE, alpha=0.6, edgecolor="white", linewidth=0.5)
    ax.set(title="Neural network on the random test split", xlabel="Simulated heating load",
           ylabel="Predicted heating load", xlim=lim, ylim=lim, aspect="equal")
    ax.grid(True)
    save(fig, "predictions.png")


if __name__ == "__main__":
    generalisation()
    predictions()
