"""
COSMIC-style SBS96 mutation signature plot from prob.txt (SBS4_GRCh38 column).
Two-row layout:
  Row 1 — C>A  C>G  C>T
  Row 2 — T>A  T>C  T>G

Output: signature_sbs4.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.transforms import blended_transform_factory

# ── Constants ─────────────────────────────────────────────────────────────────

BASES = list("ACGT")

COLORS = {
    "C>A": "#2EBAED",
    "C>G": "#000000",
    "C>T": "#DE1C14",
    "T>A": "#D4D2D2",
    "T>C": "#ADCC54",
    "T>G": "#F0D0CE",
}

ROWS = [
    ["C>A", "C>G", "C>T"],
    ["T>A", "T>C", "T>G"],
]

# Header block geometry (in axes fraction)
RECT_Y      = 1.015   # bottom of the colored header rectangle
RECT_H      = 0.08    # height of the rectangle
RECT_TEXT_Y = RECT_Y + RECT_H / 2   # vertical centre of rectangle

# ── Parse prob.txt ─────────────────────────────────────────────────────────────

df = pd.read_csv("prob.txt", sep="\t", index_col=0)
COL = "SBS4_GRCh38"

data: dict[str, dict[str, float]] = {}
for label, row in df.iterrows():
    left, ref, alt, right = label[0], label[2], label[4], label[6]
    mt = f"{ref}>{alt}"
    trinuc = left + ref + right
    data.setdefault(mt, {})[trinuc] = float(row[COL])


def ordered_bars(mt: str) -> tuple[list[float], list[str]]:
    ref = mt[0]
    vals, trinucs = [], []
    for l in BASES:
        for r in BASES:
            t = l + ref + r
            vals.append(data[mt].get(t, 0.0) * 100)
            trinucs.append(t)
    return vals, trinucs


# ── Plot ───────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 1, figsize=(12, 7), facecolor="white")
fig.subplots_adjust(hspace=0.9, bottom=0.08, top=0.93)

for ax, row_muts in zip(axes, ROWS):
    all_vals:    list[float] = []
    all_meta:    list[tuple[str, str]] = []
    bar_colors:  list[str] = []
    group_spans: list[tuple[int, int, str]] = []

    pos = 0
    for mt in row_muts:
        vals, trinucs = ordered_bars(mt)
        x0 = pos
        for v, t in zip(vals, trinucs):
            all_vals.append(v)
            all_meta.append((t, mt))
            bar_colors.append(COLORS[mt])
            pos += 1
        group_spans.append((x0, pos - 1, mt))

    xs = np.arange(len(all_vals))

    # ── Bars ──────────────────────────────────────────────────────────────────
    ax.bar(xs, all_vals, color=bar_colors, width=0.8, linewidth=0)

    # Consistent y-axis: 0–10% for both rows
    ax.set_ylim(0, 10)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlim(-0.5, len(all_vals) - 0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("white")
    ax.set_ylabel("Percentage of\nSingle Base Substitutions", fontsize=9)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.4, zorder=0)

    # ── X-axis trinucleotide labels ───────────────────────────────────────────
    # Use a single set_xticklabels call per bar so character spacing is natural.
    # Middle character (mutated base) is colored; flanking chars are black.
    # Achieved by layering: first draw full string in flanking color, then
    # overlay only the middle character in the mutation color.
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [t for t, _ in all_meta],
        rotation=90, fontsize=6.5, fontfamily="monospace",
        color="black",
    )
    ax.tick_params(axis="x", length=0, pad=2)

    # ── Colored header blocks + labels ────────────────────────────────────────
    trans = blended_transform_factory(ax.transData, ax.transAxes)

    for x0, x1, mt in group_spans:
        rect = mpatches.Rectangle(
            (x0 - 0.5, RECT_Y), x1 - x0 + 1, RECT_H,
            transform=trans, clip_on=False,
            facecolor=COLORS[mt], linewidth=0, zorder=5,
        )
        ax.add_patch(rect)
        txt_color = "white" if mt == "C>G" else "black"
        ax.text(
            (x0 + x1) / 2, RECT_TEXT_Y, mt,
            transform=trans, ha="center", va="center",
            fontsize=13, fontweight="bold",
            clip_on=False, color=txt_color, zorder=6,
        )

    # "SBS4" label top-left
    ax.text(
        0.01, 0.97, "SBS4",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=11, fontweight="bold",
    )

out = "signature_sbs4.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved → {out}")
plt.show()