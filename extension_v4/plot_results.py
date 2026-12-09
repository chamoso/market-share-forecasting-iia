"""Stage 4 figure: the two insensitivity regimes, and the absence of a payoff.

Colour follows the validated reference palette (slots 1-3, all-pairs clean for a
scatter). Category is carried by marker shape as well as hue, so the figure
survives greyscale printing and colour-vision deficiency; text stays in ink
tokens rather than series colour.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DEG = {("mean", "linear", "softmax"), ("max", "linear", "softmax"), ("sum", "linear", "softmax")}
FLOOR = 1e-8
ZERO = 1e-5

# reference palette, light surface
SURFACE = "#ffffff"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DOES, CANNOT, DIDNOT = "#2a78d6", "#eb6834", "#1baf7a"   # slots 1, 2, 3

CATEGORY = {
    "cannot": (CANNOT, "s", "cannot: degenerate by Proposition 1"),
    "didnot": (DIDNOT, "^", "did not: checkpoint is the persistence initialisation"),
    "does":   (DOES,   "o", "does: context-capable and trained"),
}
PANEL = {"orange": ("o", "Orange juice"), "tuna": ("s", "Tuna"),
         "aviation": ("^", "Aviation 2023--25"), "aviation2026": ("D", "Aviation 2026")}


def classify(record):
    if (record["pooling"], record["readout"], record["normalisation"]) in DEG:
        return "cannot"
    return "didnot" if record["best_epoch"] == 0 else "does"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=3, width=0.8)


def main():
    d = json.loads((ROOT / "summary.json").read_text())
    rows = [r for r in d["records"] if r["context"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), facecolor=SURFACE)

    # --- A: which architectures can represent context effects ---------------
    labels, pos, rng = [], [], np.random.default_rng(0)
    y = 0
    for pooling in ("mean", "max", "sum", "attention"):
        for readout in ("linear", "mlp"):
            for norm in ("softmax", "clipped"):
                sub = [r for r in rows
                       if (r["pooling"], r["readout"], r["normalisation"]) == (pooling, readout, norm)]
                if not sub:
                    continue
                for r in sub:
                    colour, marker, _ = CATEGORY[classify(r)]
                    ax1.plot(max(r["third_party_sensitivity"], FLOOR), y + rng.uniform(-.26, .26),
                             marker, ms=3.4, alpha=.8, color=colour, mec=SURFACE, mew=0.5, zorder=3)
                labels.append(f"{pooling} / {readout[:3]} / {norm[:4]}")
                pos.append(y)
                y += 1
    ax1.axvline(ZERO, color=AXIS, lw=1.1, zorder=2)
    ax1.annotate("left of this line is indistinguishable\nfrom exact insensitivity",
                 xy=(ZERO, y - 0.7), xytext=(3.5e-5, y - 0.7),
                 fontsize=7, color=INK_2, va="center",
                 arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=0.8, shrinkA=0, shrinkB=2))
    ax1.set_xscale("log")
    ax1.set_yticks(pos)
    ax1.set_yticklabels(labels, fontsize=7.5, color=INK_2)
    ax1.set_ylim(-.75, y - .25)
    ticks = [FLOOR, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(["0", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$",
                         "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$"])
    ax1.set_xlim(FLOOR / 2.2, 2.2)
    ax1.set_xlabel("Third-party sensitivity of each fit  (0 shown at the axis end)",
                   fontsize=8.5, color=INK_2)
    ax1.set_title("A",
                  fontsize=10, loc="left", color=INK, pad=10)
    for key in ("cannot", "didnot", "does"):
        colour, marker, label = CATEGORY[key]
        ax1.plot([], [], marker, color=colour, label=label, ms=5, mec=SURFACE, mew=0.5)
    leg = ax1.legend(fontsize=7.2, loc="lower right", framealpha=1, facecolor=SURFACE,
                     edgecolor=GRID, borderpad=0.7)
    for text in leg.get_texts():
        text.set_color(INK_2)

    # --- B: does that ability buy accuracy? ---------------------------------
    median = {}
    for r in rows:
        median.setdefault((r["dataset"], r["pooling"], r["readout"], r["normalisation"]), []).append(r)
    for c in d["contrasts"]:
        key = (c["dataset"], c["pooling"], c["readout"], c["normalisation"])
        recs = median.get(key, [])
        if not recs:
            continue
        s = max(np.median([r["third_party_sensitivity"] for r in recs]), FLOOR)
        colour = CATEGORY[classify(recs[0])][0]
        marker = PANEL[c["dataset"]][0]
        ax2.plot([s, s], [c["lo"], c["hi"]], color=colour, alpha=.30, lw=1.6,
                 solid_capstyle="round", zorder=2)
        ax2.plot(s, c["mean"], marker, color=colour, ms=5.4, mec=SURFACE, mew=0.8, zorder=3)
    ax2.axhline(0, color=AXIS, lw=1.1, zorder=2)
    ax2.axvline(ZERO, color=AXIS, lw=1.1, zorder=2)
    ax2.set_xscale("log")
    ax2.set_xlabel("Third-party sensitivity of the cell (median over folds and seeds)",
                   fontsize=8.5, color=INK_2)
    ax2.set_ylabel("Held-out TV, contextual minus context-free control\n(below zero favours context)",
                   fontsize=8.5, color=INK_2)
    ax2.set_title("B",
                  fontsize=10, loc="left", color=INK, pad=10)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(["0", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$",
                         "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$"])
    ax2.set_xlim(FLOOR / 2.2, 2.2)
    for key, (marker, label) in PANEL.items():
        ax2.plot([], [], marker, color=MUTED, label=label, ms=5, mec=SURFACE, mew=0.8)
    leg = ax2.legend(fontsize=7.2, loc="lower left", framealpha=1, facecolor=SURFACE,
                     edgecolor=GRID, borderpad=0.7,
                     title="shape: panel   ·   colour: as in A")
    leg.get_title().set_fontsize(7.2)
    leg.get_title().set_color(MUTED)
    for text in leg.get_texts():
        text.set_color(INK_2)

    for ax in (ax1, ax2):
        style(ax)
    fig.tight_layout()
    for ext in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"architecture_audit.{ext}", dpi=220, bbox_inches="tight",
                    facecolor=SURFACE)
    print("written architecture_audit.png / .svg")


if __name__ == "__main__":
    main()
