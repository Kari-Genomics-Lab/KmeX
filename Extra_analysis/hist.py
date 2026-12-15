"""
Histogram of distances to the representative segment.
Uses ChromosomeRepresentativeSelection methods — pickles are loaded from cache.

Usage examples:
  # One pickle → single histogram
  python hist.py outputs/cache_pickles/Human/chr_1_len_500000_kmer_6_dist_DSSIM_distance_matrix.pickle

  # 2-3 pickles → overlaid colored histograms
  python hist.py path/chr_1_...pickle path/chrY_...pickle path/chr21_...pickle

  # All distance-matrix pickles found under outputs/ → one pooled histogram
  python hist.py --all

  # Optional tweaks
  python hist.py path1.pickle path2.pickle --bins 80 --alpha 0.6
"""

import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from representative_selection import ChromosomeRepresentativeSelection


# ── Parse pickle path into constructor arguments ──────────────────────────────

def parse_path(path: Path) -> dict:
    """
    Extract (specie, chr_name, segment_length, kmer, distance_metric) from a
    distance-matrix pickle path of the form:
      outputs/cache_pickles/{specie}/chr_{name}_len_{L}_kmer_{k}_dist_{metric}_distance_matrix.pickle
    """
    specie = path.parent.name
    m = re.search(
        r"chr_(.+?)_len_(\d+)_kmer_(\d+)_dist_(\w+)_distance_matrix",
        path.stem,
    )
    if not m:
        raise ValueError(f"Cannot parse parameters from filename: {path.name}")
    chr_name, length, kmer, metric = m.groups()
    return {
        "specie": specie,
        "chr_name": chr_name,
        "segment_length": int(length),
        "kmer": int(kmer),
        "distance_metric": metric,
    }


def label_from_path(path: Path) -> str:
    p = parse_path(path)
    return f"chromosome {p['chr_name']}"


# ── Get distances using RepresentativeSelection methods ───────────────────────

def get_distances(path: Path) -> np.ndarray:
    p = parse_path(path)
    sel = ChromosomeRepresentativeSelection(
        p["specie"],
        p["kmer"],
        p["distance_metric"],
        segment_length=p["segment_length"],
    )
    ror = sel.get_representative_of_representatives()
    return sel.get_distance_from_representative(p["chr_name"], ror)


# ── Plot ──────────────────────────────────────────────────────────────────────

PALETTE = ["#6B4F9E", "#B5883A"] #"#4292B2",


def plot_histograms(pkl_paths: list[Path], pool: bool, bins: int, alpha: float):
    fig, ax = plt.subplots(figsize=(10, 3), facecolor="white")

    from matplotlib.lines import Line2D

    legend_handles = []

    def _add_vlines(dists, color, label, show_stats):
        legend_handles.append(Line2D([0], [0], color=color, linewidth=2, label=label))
        if show_stats:
            mean   = dists.mean()
            median = np.median(dists)
            ax.axvline(mean,   color="black", linestyle="--",       linewidth=1.5)
            ax.axvline(median, color="black", linestyle=(0, (2, 2)), linewidth=1.0)
            legend_handles.append(Line2D([0], [0], color="black", linestyle="--",
                                         linewidth=1.5, label=f"mean = {mean:.3f}"))
            legend_handles.append(Line2D([0], [0], color="black", linestyle=(0, (2, 2)),
                                         linewidth=1.0, label=f"median = {median:.3f}"))

    if pool:
        all_dists = []
        for p in pkl_paths:
            print(f"Loading {p.name} …")
            all_dists.append(get_distances(p))
        combined = np.concatenate(all_dists)
        ax.hist(combined, bins=bins, color=PALETTE[0], alpha=0.85,
                edgecolor="white", linewidth=0.4)
        _add_vlines(combined, PALETTE[0], f"Across all chromosomes", show_stats=True)

    else:
        single = len(pkl_paths) == 1
        for i, p in enumerate(pkl_paths):
            print(f"Loading {p.name} …")
            dists = get_distances(p)
            color = PALETTE[i % len(PALETTE)]
            ax.hist(dists, bins=bins, alpha=alpha, color=color,
                    edgecolor="white", linewidth=0.3)
            _add_vlines(dists, color, label_from_path(p), show_stats=single)

    ax.legend(handles=legend_handles, fontsize=9, framealpha=0.8)

    ax.set_xlabel("DSSIM Distance to representative", fontsize=11)
    ax.set_ylabel("Segment Counts", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("white")
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    out = f"hist_output.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved → {out}")
    # plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Histogram of distances to the representative segment."
    )
    parser.add_argument(
        "pickles", nargs="*",
        help="Distance-matrix pickle file(s). 1 file = single histogram; "
             "2+ files = overlaid colored histograms.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Find all *_distance_matrix.pickle files under outputs/cache_pickles/ "
             "and combine them into one pooled histogram.",
    )
    parser.add_argument("--bins", type=int, default=50, help="Number of histogram bins (default: 50)")
    parser.add_argument("--alpha", type=float, default=0.55, help="Bar opacity for overlaid plots (default: 0.55)")
    args = parser.parse_args()

    if args.all:
        root = Path("outputs/cache_pickles")
        pkl_paths = sorted(root.rglob("*_distance_matrix.pickle"))
        if not pkl_paths:
            print(f"No *_distance_matrix.pickle files found under {root}/")
            return
        print(f"Found {len(pkl_paths)} pickle(s):")
        for p in pkl_paths:
            print(f"  {p}")
        plot_histograms(pkl_paths, pool=True, bins=args.bins, alpha=args.alpha)

    elif args.pickles:
        pkl_paths = [Path(p) for p in args.pickles]
        missing = [p for p in pkl_paths if not p.exists()]
        if missing:
            for p in missing:
                print(f"File not found: {p}")
            return
        pool = len(pkl_paths) == 1
        plot_histograms(pkl_paths, pool=pool, bins=args.bins, alpha=args.alpha)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
