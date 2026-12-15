"""Rebuild the README chart from the published scores with python results/plot_gains.py."""
import csv
from pathlib import Path

from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
MODELS = ("PSR", "Mix75", "Mixed", "Mix25", "NSR")
INK, MUTED, ACCENT = "#162f47", "#49647e", "#007869"


def main():
    with (HERE / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["model"]: r for r in csv.DictReader(stream)
                if r["split"] == "test" and r["status"] == "completed"}

    fig = Figure(figsize=(12, 4.55), facecolor="white")
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.70, bottom=.12, wspace=.17)
    fig.text(.025, .90, "GSM8K gains over Base", size=19, weight="bold", color=INK)
    fig.text(.975, .91, "Percentage points (pp)", ha="right", size=13, color=MUTED)

    for ax, k in zip(axes, (1, 2, 4, 6)):
        key = f"pass{k}"
        base = float(rows["base"][key])
        gains = [100 * (float(rows[name.lower()][key]) - base) for name in MODELS]
        best = max(gains)
        ax.set_title(f"pass@{k}", loc="left", pad=12, size=14, weight="bold", color=INK)
        ax.set_title(f"Base {base:.2%}", loc="right", pad=12, size=11, color=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe8ee", linewidth=.9)
        ax.axvline(0, color="#adbfce", linewidth=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=11, colors=MUTED)
        for i, gain in enumerate(gains):
            lead = gain == best
            ax.barh(i, gain, height=.55, color=ACCENT if lead else "#88a9cb")
            ax.annotate(f"{gain:+.2f}", (gain, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=11.5, color=ACCENT if lead else INK,
                        weight="bold" if lead else "normal")

    axes[0].set_yticks(range(len(MODELS)), MODELS, size=12, weight="bold", color=INK)
    axes[0].set_ylim(len(MODELS) - .5, -.5)
    axes[0].set_xticks([0, 2, 4, 6])
    axes[0].set_xlim(0, 6.8)
    fig.savefig(HERE / "test_comparison.png", dpi=200)


if __name__ == "__main__":
    main()
