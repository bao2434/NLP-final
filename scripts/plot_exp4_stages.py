"""Small multiples for Exp 4: mean time per question of P0 and P at k = 5 and k = 10, one panel
per stage that both methods have, plus the context-construction subtotal and the total.

    uv run --no-project --with matplotlib python scripts/plot_exp4_stages.py

Root selection is left out: P has no root-selection step (it takes the top k claims directly).
Reads results/exp4_roots-*/scored.jsonl (unrounded means) and writes
figures/exp4_latency_stages_grid.pdf and .png. Each panel has its own y scale (stage times
range from milliseconds to minutes); every scale starts at 0. No title.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

TEXT_PRIMARY, TEXT_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
COLORS = {"P0": "#257de0", "P": "#f47230"}   # categorical slots 1 and 2 (validated on white)
PANELS = [("query_prep", "Query preparation"), ("retrieval", "Retrieval"),
          ("claim_extraction", "Claim extraction"), ("relevance", "Claim relevance scoring"),
          ("triple_extraction", "Triple extraction"), ("graph", "Graph construction"),
          ("summarization", "Layerwise summarization"), ("final_compression", "Final compression"),
          ("attribution", "Source attribution"), ("qa", "Question answering"),
          ("answer_extraction", "Answer extraction"),
          ("context_build", "Context construction\n(subtotal)"), ("end_to_end", "Total (end to end)")]
KS = [5, 10]


def load_means() -> dict[tuple[str, int], dict[str, float]]:
    path = next((ROOT / "results").glob("exp4_roots-*/scored.jsonl"))
    acc: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "done":
            acc[(r["arm"], int(r["variant"].split("=")[1]))].append(r["latency"])
    for key, runs in acc.items():
        assert len(runs) == 100, (key, len(runs))
    return {key: {s: sum(x.get(s, 0.0) for x in runs) / len(runs) for s, _ in PANELS}
            for key, runs in acc.items()}


def fmt(v: float) -> str:
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    if v >= 0.1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def main() -> None:
    means = load_means()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    ncols, nrows = 5, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 7.8))
    for ax in axes.flat[len(PANELS):]:
        ax.set_visible(False)

    for ax, (stage, title) in zip(axes.flat, PANELS):
        series = {m: [means[(m, k)][stage] for k in KS] for m in ("P0", "P")}
        shared = all(abs(a - b) < 1e-6 for a, b in zip(series["P0"], series["P"]))
        top = max(max(v) for v in series.values())
        ymax = top * 1.28 if top > 0 else 1
        for m, width, size in (("P0", 4.5, 8), ("P", 2, 6)):   # P0 drawn wider underneath
            ax.plot(KS, series[m], color=COLORS[m], linewidth=width if shared else 2,
                    marker="o", markersize=size if shared else 7, markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3)
        if shared:   # one value per k, identical for both methods
            for k, v in zip(KS, series["P0"]):
                ax.annotate(fmt(v), (k, v), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8, color=TEXT_PRIMARY)
            ax.text(0.5, 0.06, "shared: identical for P0 and P", transform=ax.transAxes,
                    ha="center", fontsize=7.5, color=TEXT_SECONDARY, style="italic")
        else:
            for m in ("P0", "P"):
                for k, v in zip(KS, series[m]):
                    other = series["P" if m == "P0" else "P0"][KS.index(k)]
                    # the lower series' labels go under its points, unless that would run into
                    # the x axis (point in the bottom fifth of the panel)
                    below = v < other and v > 0.2 * ymax
                    ax.annotate(fmt(v), (k, v), textcoords="offset points",
                                xytext=(0, -13 if below else 7), ha="center", fontsize=8,
                                color=TEXT_PRIMARY)
        ax.set_title(title, fontsize=9.5, color=TEXT_PRIMARY, loc="left", fontweight="bold")
        ax.set_xticks(KS)
        ax.set_xticklabels(["k = 5", "k = 10"])
        ax.set_xlim(3.2, 11.8)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=8)

    handles = [Line2D([], [], color=COLORS[m], linewidth=2, marker="o", markersize=7,
                      markeredgecolor="white", label=m) for m in ("P0", "P")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.0))
    fig.supylabel("Mean time per question (s)", color=TEXT_SECONDARY, fontsize=10)
    fig.supxlabel("Number of roots (k)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"exp4_latency_stages_grid.{ext}", dpi=300, facecolor="white")
    print("wrote figures/exp4_latency_stages_grid.pdf and .png")


if __name__ == "__main__":
    main()
