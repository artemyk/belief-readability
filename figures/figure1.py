"""Figure 1: schematic of the paper's one-line claim, drawn as a sentence across four panels.

The schematic uses three readability levels, chosen to match the measured held-out R² in the result figures:
readable (few dice; the process that speaks next), partly readable (many dice; the other processes when the order
varies), not readable (the other processes when the order is fixed).

Usage: python figure1.py [output.png]
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from paper_style import TEXT_WIDTH_IN, apply_style, save

VIRIDIS = plt.get_cmap("viridis")
READABLE, PARTLY, NOT_READABLE = VIRIDIS(0.93), VIRIDIS(0.52), VIRIDIS(0.1)
TEXT_COLOUR_ON = {READABLE: "black", PARTLY: "white", NOT_READABLE: "white"}
TOKEN_COLOURS = {"x": "#f28b82", "y": "#f8a072", "z": "#fdc15f"}
ETA_LABELS = ["$\\eta^x$", "$\\eta^y$", "$\\eta^z$"]

HEAD_Y = 3.38                 # top of the panel headings
NOTE_Y = 2.62                 # top of the panel notes
TOKEN_Y, TOKEN_H = 0.78, 0.36  # token row of panels 2-4
BELIEF_Y, BELIEF_H = -0.12, 0.42  # belief row of panels 2-4
PANEL_X = (3.55, 7.2, 10.75)  # left edges of panels 2-4


def box(ax, x, y, w, h, fc, text, tc="black", fs=10, ls="-", ec="none", rounding=0.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={rounding}", fc=fc, ec=ec, ls=ls, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#444444",
                                 shrinkA=0, shrinkB=0))


def note(ax, x_left, y, text):
    ax.text(x_left, y, text, ha="left", va="top", fontsize=8, color="#444444")


def heading(ax, x_left, text, separator=True):
    ax.text(x_left, HEAD_Y, text, ha="left", va="top", fontsize=9, fontweight="bold")
    if separator:
        ax.plot([x_left - 0.2, x_left - 0.2], [0.25, HEAD_Y], color="#dddddd", lw=0.8)


def tokens_with_gap(ax, x_left, labels, colours, split, tw=0.5, tg=0.06, gap_w=0.3, dashed_last=False):
    """Token boxes with a gap before index `split`; returns the x of the gap's centre and the right end."""
    x, gap_x = x_left, None
    for i, (label, colour) in enumerate(zip(labels, colours)):
        if i == split:
            gap_x = x - tg + gap_w / 2
            x += gap_w - tg
        last = dashed_last and i == len(labels) - 1
        box(ax, x, TOKEN_Y, tw, TOKEN_H, "white" if last else colour, label, fs=9,
            ec="#888888" if last else "none", ls="--" if last else "-")
        x += tw + tg
    return gap_x, x


def belief_row(ax, x_left, labels, levels, sw=0.55, sg=0.06):
    xs = [x_left + i * (sw + sg) for i in range(len(labels))]
    for x, label, level in zip(xs, labels, levels):
        box(ax, x, BELIEF_Y, sw, BELIEF_H, level, label, tc=TEXT_COLOUR_ON[level], fs=9)
    return xs[0], xs[-1] + sw


def connect(ax, gap_x, left, right):
    y_mid = (TOKEN_Y + BELIEF_Y + BELIEF_H) / 2
    ax.plot([gap_x, gap_x], [TOKEN_Y + 0.02, y_mid], color="#666666", lw=0.8)
    ax.plot([left + 0.1, right - 0.1], [y_mid, y_mid], color="#666666", lw=0.8)
    for x in (left + 0.1, right - 0.1):
        ax.plot([x, x], [y_mid, BELIEF_Y + BELIEF_H + 0.03], color="#666666", lw=0.8)


def interleaving_panel(ax, x_left, heading_text, note_text, levels, order_label):
    heading(ax, x_left, heading_text)
    note(ax, x_left, NOTE_Y, note_text)
    gap_x, x_end = tokens_with_gap(ax, x_left, ["$x_t$", "$y_t$", "$z_t$"],
                                   [TOKEN_COLOURS["x"], TOKEN_COLOURS["y"], TOKEN_COLOURS["z"]], split=1)
    ax.text(x_end + 0.05, TOKEN_Y + TOKEN_H / 2, order_label, ha="left", va="center", fontsize=8)
    ax.text(x_left + 0.5 + 0.3 + 0.25, TOKEN_Y + TOKEN_H + 0.03, "next", ha="center", va="bottom", fontsize=7.5,
            color="#444444")
    left, right = belief_row(ax, x_left, ETA_LABELS, levels)
    connect(ax, gap_x, left, right)


def draw():
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 1.87))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 13.95)
    ax.set_ylim(-0.45, 3.45)
    ax.axis("off")

    # panel 1: setup
    heading(ax, 0.15, "Transformers", separator=False)
    x0, w, gap, yb = 0.15, 0.52, 0.08, 0.85
    for i, (g, k) in enumerate([("x", 1), ("y", 1), ("z", 1), ("x", 2)]):
        xi = x0 + i * (w + gap)
        box(ax, xi, yb, w, 0.42, TOKEN_COLOURS[g], f"${g}_{k}$", fs=9)
        arrow(ax, xi + w / 2, yb + 0.45, xi + w / 2, yb + 0.65)
    box(ax, x0 + 4 * (w + gap), yb, w, 0.42, "white", "?", ec="#888888", ls="--", fs=9)
    box(ax, x0, yb + 0.65, 4 * (w + gap) - gap, 0.55, "#eeeeee", "transformer", fs=9)
    x_probe = x0 + 3 * (w + gap) + w / 2
    arrow(ax, x_probe, yb + 1.22, x_probe, yb + 1.62)
    ax.text(x_probe, yb + 1.66, "$\\eta$", ha="center", va="bottom", fontsize=11)
    ax.text(x_probe - 0.22, yb + 1.45, "probe: readable?", ha="right", va="center", fontsize=8)
    ax.text(x0, yb - 0.08, "Three processes emit $x_t$, $y_t$, $z_t$\nin turn.", ha="left", va="top", fontsize=8,
            color="#444444")

    # panel 2: dice
    p2, p3, p4 = PANEL_X
    heading(ax, p2, "form small beliefs readily,\nlarge ones reluctantly,")
    note(ax, p2, NOTE_Y, "Each sequence is rolled with one\nof $K$ dice. The probe reads the\nbelief $\\eta$ about which die.")
    gap_x, _ = tokens_with_gap(ax, p2, ["3", "1", "6", "?"], ["#d9d9d9"] * 4, split=3, dashed_last=True)
    left, right = belief_row(ax, p2, ["$\\eta$", "$\\eta$"], [READABLE, PARTLY], sw=1.0, sg=0.5)
    connect(ax, gap_x, left, right)
    for x, label in ((p2 + 0.5, "few dice"), (p2 + 2.0, "many dice")):
        ax.text(x, BELIEF_Y - 0.06, label, ha="center", va="top", fontsize=8)

    # panels 3 and 4: interleaving
    interleaving_panel(ax, p3, "ignore processes that\ncannot speak next,",
                       "The order is always $x_t, y_t, z_t$.\nBefore $y_t$, the $x$ and $z$\nprocesses cannot speak next.\n"
                       "Only $\\eta^y$ is readable.", [NOT_READABLE, READABLE, NOT_READABLE], "fixed order")
    interleaving_panel(ax, p4, "are lazy enough to keep\nbeliefs they don't need.",
                       "Sometimes the order changes.\n$y$ or $z$ may speak next.\n$x$ cannot, yet $\\eta^x$\nstays readable.",
                       [PARTLY, READABLE, PARTLY], "order varies")
    for x in PANEL_X:
        ax.plot([x - 0.2, x - 0.2], [-0.4, HEAD_Y], color="#dddddd", lw=0.8)
    return fig


if __name__ == "__main__":
    apply_style()
    figure = draw()
    save(figure, sys.argv[1] if len(sys.argv) > 1 else "figure1.png")
