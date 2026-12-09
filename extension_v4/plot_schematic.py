"""Schematic of the architecture family and the point at which context cancels."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
# reference palette, light surface
SURFACE = "#ffffff"
BLUE, RED = "#2a78d6", "#eb6834"      # categorical slots 1 and 2
INK, GREY, LINE = "#0b0b0b", "#52514e", "#c3c2b7"


def box(ax, x, y, w, h, text, fc=SURFACE, ec=LINE, fs=8.5, lw=1.1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3, color=INK)


def arrow(ax, x1, y1, x2, y2, colour=LINE, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 color=colour, lw=lw, ls=ls, zorder=1,
                                 shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(11.6, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.025, 0.87)   # top just above the own-path box; room for the dashed frame of box (c), which reaches below y = 0
    ax.axis("off")


    # --- the pipeline -------------------------------------------------------
    row, h = .50, .155
    box(ax, .015, row, .135, h, "alternatives\n$x_1,\\dots,x_b$")
    box(ax, .185, row, .135, h, "shared encoder\n$z_j=\\phi(x_j)$")
    box(ax, .360, .715, .165, .135, "own path:  $z_j$", fc="#e6f0fc")
    box(ax, .360, .285, .165, .135, "pooled context\n$c(X)=\\Gamma(\\{\\!\\{z_k\\}\\!\\})$", fc="#fdeee6")
    box(ax, .565, row, .135, h, "readout\n$s_j$")
    box(ax, .740, row, .120, h, "normalise\n$q=U(s)$")
    box(ax, .880, row, .105, h, "shares\n$q\\in\\Delta^{b-1}$")

    mid = row + h / 2
    arrow(ax, .150, mid, .185, mid)
    arrow(ax, .320, mid, .360, .783)
    arrow(ax, .320, mid, .360, .353, colour=RED)
    arrow(ax, .525, .783, .565, mid + .035)
    arrow(ax, .525, .353, .565, mid - .035, colour=RED)
    arrow(ax, .700, mid, .740, mid)
    arrow(ax, .860, mid, .880, mid)

    ax.plot([.015, .985], [.215, .215], color="#e1e0d9", lw=.9)

    # --- the cancellation ---------------------------------------------------
    ax.text(.455, .140, "$s_j=$", ha="left", va="center", fontsize=11.5, color=INK)
    ax.text(.512, .140, "$W_1^{\\top}z_j+o_j$", ha="left", va="center", fontsize=11.5, color=BLUE)
    ax.text(.644, .140, "$+$", ha="left", va="center", fontsize=11.5, color=INK)
    ax.text(.674, .140, "$W_2^{\\top}c(X)+\\beta$", ha="left", va="center", fontsize=11.5, color=RED)
    ax.plot([.512, .638], [.113, .113], color=BLUE, lw=1.0)
    ax.plot([.674, .822], [.113, .113], color=RED, lw=1.0)
    ax.text(.575, .086, "depends on $j$", ha="center", va="center", fontsize=7.8, color=BLUE)
    ax.text(.748, .086, "same for every $j$", ha="center", va="center", fontsize=7.8, color=RED)
    ax.text(.662, .034,
            "softmax is shift invariant, so the common term cancels exactly:\n"
            "$q_i/(q_i+q_j)$ is free of $c(X)$ and the context has no effect at all",
            ha="center", va="center", fontsize=8.6, color=RED)

    # --- what breaks it -----------------------------------------------------
    ax.text(.015, .186, "Break any one of the three and the context survives:",
            fontsize=8.6, color=INK, va="center")
    for i, label in enumerate([
            "(a) nonlinear readout",
            "(b) element-dependent context, e.g. attention",
            "(c) normalisation that is not shift invariant"]):
        box(ax, .015, .122 - i * .058, .360, .034, label, fc="white", ec=BLUE, fs=7.8, lw=.9, ls="--")

    for ext in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"schematic.{ext}", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    print("written schematic.png / .svg")


if __name__ == "__main__":
    main()
