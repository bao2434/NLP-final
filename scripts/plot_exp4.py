"""Line chart for Exp 4: mean end-to-end time per question of P0 and P at k = 5 and k = 10.

    uv run --with matplotlib python scripts/plot_exp4.py

Reads figures/exp4_latency.csv (written by scripts/make_tables.py) and writes
figures/exp4_latency_vs_k.pdf (for LaTeX) and figures/exp4_latency_vs_k.png. No title: the
caption goes in the paper.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"P0": "#257de0", "P": "#f47230"}   # categorical slots 1 and 2 (validated on white)


def load_totals() -> dict[str, dict[int, float]]:
    with open(FIG / "exp4_latency.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, total = rows[0], next(r for r in rows if r[0].startswith("Total"))
    out: dict[str, dict[int, float]] = {}
    for col, value in zip(header[1:], total[1:]):
        m = re.match(r"(P0|P) \(k = (\d+)\)", col)
        out.setdefault(m.group(1), {})[int(m.group(2))] = float(value)
    return out


def main() -> None:
    data = load_totals()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for method in ("P0", "P"):
        ks = sorted(data[method])
        ys = [data[method][k] for k in ks]
        ax.plot(ks, ys, color=COLORS[method], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for k, y in zip(ks, ys):   # value labels (4 points only), in text ink
            ax.annotate(f"{y:.0f}", (k, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9, color=TEXT_PRIMARY)
        ax.annotate(method, (ks[-1], ys[-1]), textcoords="offset points", xytext=(12, -4),
                    ha="left", fontsize=10, fontweight="bold", color=TEXT_PRIMARY)

    ax.set_xticks([5, 10])
    ax.set_xticklabels(["k = 5", "k = 10"])
    ax.set_xlim(4, 11.2)
    ax.set_ylim(0, 720)
    ax.set_xlabel("Number of roots (k)", color=TEXT_SECONDARY)
    ax.set_ylabel("Mean end-to-end time per question (s)", color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"exp4_latency_vs_k.{ext}", dpi=300, facecolor="white")
    print("wrote figures/exp4_latency_vs_k.pdf and .png")


if __name__ == "__main__":
    main()
