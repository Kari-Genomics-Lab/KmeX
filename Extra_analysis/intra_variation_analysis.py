"""
Intragenomic variation analysis for a single species.

Each pickle contains a list of 1D numpy arrays (one per chromosome).
Each value = DSSIM distance of a 500kb segment from the genome-wide representative.
High value → segment is very different from the typical genome composition.

Deviant detection methods
─────────────────────────
  'iqr'       : segments above Q3 + 1.5 * IQR  (robust, distribution-free)
  'zscore'    : segments with z-score > threshold  (assumes rough normality)
  'threshold' : segments above a fixed absolute value  (domain-specific)
  'histogram' : segments beyond the first valley after the main peak
                (data-driven; works well for bimodal distributions)

Additional metrics reported per chromosome and genome-wide
──────────────────────────────────────────────────────────
  • Mean, median, std, IQR, CV (coefficient of variation)
  • Skewness and kurtosis
  • Bimodality coefficient  BC = (skew² + 1) / kurtosis  — BC > 0.555 → bimodal
  • Shannon entropy of the binned distribution
  • Deviant count and fraction under each method
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import argrelmin


# ── loading ───────────────────────────────────────────────────────────────────

def load_distances(pickle_path):
    with open(pickle_path, 'rb') as f:
        return pickle.load(f)


# ── deviant detection ─────────────────────────────────────────────────────────

def deviant_iqr(arr, multiplier=1.5):
    q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
    threshold = q3 + multiplier * (q3 - q1)
    mask = arr > threshold
    return mask, float(threshold)


def deviant_zscore(arr, z_thresh=2.0):
    z = np.abs(stats.zscore(arr))
    mask = z > z_thresh
    return mask, float(z_thresh)


def deviant_fixed(arr, threshold=0.3):
    mask = arr > threshold
    return mask, float(threshold)


def deviant_histogram(arr, n_bins=50):
    """
    Find the first valley after the main peak in the histogram and count
    segments beyond it.  Works best for bimodal distributions (euchromatin /
    heterochromatin).  Falls back to IQR if no valley is found.
    """
    counts, edges = np.histogram(arr, bins=n_bins)
    centers = (edges[:-1] + edges[1:]) / 2
    peak_idx = int(np.argmax(counts))

    # Look for local minima to the right of the main peak
    right_counts = counts[peak_idx:]
    local_min_rel = argrelmin(right_counts, order=2)[0]

    if len(local_min_rel) > 0:
        valley_idx = peak_idx + local_min_rel[0]
        threshold = float(centers[valley_idx])
    else:
        # No valley found — fall back to IQR threshold
        _, threshold = deviant_iqr(arr)

    mask = arr > threshold
    return mask, threshold


# ── per-array statistics ──────────────────────────────────────────────────────

def bimodality_coefficient(arr):
    """BC = (skew² + 1) / kurtosis.  BC > 0.555 suggests bimodality."""
    sk = stats.skew(arr)
    ku = stats.kurtosis(arr, fisher=False)   # Pearson (normal = 3)
    if ku == 0:
        return float('nan')
    return float((sk ** 2 + 1) / ku)


def shannon_entropy(arr, n_bins=50):
    counts, _ = np.histogram(arr, bins=n_bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def summarise(arr, chr_name,
              iqr_mult=1.5, z_thresh=2.0, fixed_thresh=0.3):
    """Return a dict of all metrics for one chromosome array."""
    n = len(arr)
    q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
    iqr = q3 - q1
    cv = arr.std() / arr.mean() if arr.mean() != 0 else float('nan')

    m_iqr,   t_iqr   = deviant_iqr(arr, iqr_mult)
    m_z,     t_z     = deviant_zscore(arr, z_thresh)
    m_fixed, t_fixed = deviant_fixed(arr, fixed_thresh)
    m_hist,  t_hist  = deviant_histogram(arr)

    return {
        'chr':            chr_name,
        'n_segments':     n,
        # central tendency & spread
        'mean':           float(arr.mean()),
        'median':         float(np.median(arr)),
        'std':            float(arr.std()),
        'iqr':            float(iqr),
        'cv':             float(cv),
        # shape
        'skewness':       float(stats.skew(arr)),
        'kurtosis':       float(stats.kurtosis(arr)),
        'bimodality_bc':  bimodality_coefficient(arr),
        'entropy':        shannon_entropy(arr),
        # deviants
        'deviant_iqr_n':      int(m_iqr.sum()),
        'deviant_iqr_frac':   float(m_iqr.mean()),
        'deviant_iqr_thresh': t_iqr,
        'deviant_z_n':        int(m_z.sum()),
        'deviant_z_frac':     float(m_z.mean()),
        'deviant_z_thresh':   t_z,
        'deviant_fixed_n':    int(m_fixed.sum()),
        'deviant_fixed_frac': float(m_fixed.mean()),
        'deviant_fixed_thresh': t_fixed,
        'deviant_hist_n':     int(m_hist.sum()),
        'deviant_hist_frac':  float(m_hist.mean()),
        'deviant_hist_thresh': t_hist,
    }


# ── reporting ─────────────────────────────────────────────────────────────────

def print_summary_table(records):
    header = (f"{'Chr':>5}  {'N':>5}  {'Mean':>6}  {'Std':>6}  "
              # f"{'Skew':>6}  {'BC':>6}  {'Entr':>5}  "
              # f"{'IQR dev':>7}  {'Z dev':>6}  {'Fix dev':>7}  {'Hist dev':>8}"
              f"{'IQR dev':>7} {'Fix dev':>7}")
    print(header)
    print("─" * len(header))
    for r in records:
        print(
            f"{r['chr']:>5}  {r['n_segments']:>5}  {r['mean']:>6.3f}  {r['std']:>6.3f}  "
            # f"{r['skewness']:>6.2f}  {r['bimodality_bc']:>6.3f}  {r['entropy']:>5.2f}  "
            f"{r['deviant_iqr_n']:>4} ({r['deviant_iqr_frac']:>4.1%})  "
            # f"{r['deviant_z_n']:>3} ({r['deviant_z_frac']:>4.1%})  "
            f"{r['deviant_fixed_n']:>4} ({r['deviant_fixed_frac']:>4.1%})  "
            # f"{r['deviant_hist_n']:>4} ({r['deviant_hist_frac']:>4.1%})"
        )


def print_genome_wide(all_distances, chr_names,
                      iqr_mult=1.5, z_thresh=2.0, fixed_thresh=0.3):
    pooled = np.concatenate(all_distances)
    print(f"\n{'─'*60}")
    print("Genome-wide summary")
    print(f"{'─'*60}")
    print(f"  Total segments : {len(pooled):,}")
    print(f"  Mean           : {pooled.mean():.4f}")
    print(f"  Median         : {np.median(pooled):.4f}")
    print(f"  Std            : {pooled.std():.4f}")
    # print(f"  Skewness       : {stats.skew(pooled):.4f}")
    # print(f"  Kurtosis       : {stats.kurtosis(pooled):.4f}")
    # print(f"  Bimodality BC  : {bimodality_coefficient(pooled):.4f}  "
    #       f"({'bimodal' if bimodality_coefficient(pooled) > 0.555 else 'unimodal'})")
    # print(f"  Entropy        : {shannon_entropy(pooled):.4f} bits")

    for label, (mask, thresh) in [
        ('IQR',      deviant_iqr(pooled, iqr_mult)),
        # ('Z-score',  deviant_zscore(pooled, z_thresh)),
        ('Fixed',    deviant_fixed(pooled, fixed_thresh)),
        # ('Histogram', deviant_histogram(pooled)),
    ]:
        print(f"  Deviants ({label:<10}thresh={thresh:.3f}): "
              f"{mask.sum():>5} ({mask.mean():.1%})")


# ── visualisation ─────────────────────────────────────────────────────────────

def plot_chromosome_histograms(all_distances, chr_names, fixed_thresh=0.3,
                               save_path=None):
    """One histogram per chromosome with IQR and fixed-threshold deviant lines."""
    n = len(chr_names)
    ncols = 6
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 3, nrows * 2.5))
    axes = np.array(axes).flatten()

    for idx, (arr, name) in enumerate(zip(all_distances, chr_names)):
        ax = axes[idx]
        ax.hist(arr, bins=40, color='steelblue', alpha=0.75, edgecolor='none')

        _, t_iqr  = deviant_iqr(arr)
        _, t_hist = deviant_histogram(arr)

        ax.axvline(t_iqr,        color='tomato',   linestyle='--',
                   linewidth=1.2, label=f'IQR ({t_iqr:.2f})')
        ax.axvline(fixed_thresh, color='orange',   linestyle=':',
                   linewidth=1.2, label=f'Fixed ({fixed_thresh})')
        ax.axvline(t_hist,       color='purple',   linestyle='-.',
                   linewidth=1.2, label=f'Hist ({t_hist:.2f})')

        n_dev = int((arr > t_hist).sum())
        ax.set_title(f"chr {name}  dev={n_dev}", fontsize=8)
        ax.set_xlabel("DSSIM", fontsize=7)
        ax.tick_params(labelsize=6)
        if idx == 0:
            ax.legend(fontsize=5)

    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Per-chromosome intragenomic variation (DSSIM from representative)",
                 y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_deviant_fractions(records, save_path=None):
    """Bar chart comparing deviant fraction per chromosome across all methods."""
    chr_names = [r['chr'] for r in records]
    x = np.arange(len(chr_names))
    width = 0.22

    fig, ax = plt.subplots(figsize=(max(12, len(chr_names) * 0.6), 5))
    ax.bar(x - 1.5*width, [r['deviant_iqr_frac']   for r in records],
           width, label='IQR',       color='tomato',   alpha=0.8)
    ax.bar(x - 0.5*width, [r['deviant_z_frac']     for r in records],
           width, label='Z-score',   color='steelblue', alpha=0.8)
    ax.bar(x + 0.5*width, [r['deviant_fixed_frac'] for r in records],
           width, label='Fixed',     color='orange',   alpha=0.8)
    ax.bar(x + 1.5*width, [r['deviant_hist_frac']  for r in records],
           width, label='Histogram', color='purple',   alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(chr_names, rotation=45, ha='right')
    ax.set_ylabel("Fraction of deviant segments")
    ax.set_title("Deviant segment fraction per chromosome (four detection methods)")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_shape_metrics(records, save_path=None):
    """Scatter: bimodality coefficient vs entropy, annotated by chromosome."""
    fig, ax = plt.subplots(figsize=(8, 6))
    bcs  = [r['bimodality_bc'] for r in records]
    ents = [r['entropy']       for r in records]

    sc = ax.scatter(bcs, ents, c=[r['deviant_hist_frac'] for r in records],
                    cmap='RdYlGn_r', s=70, zorder=3)
    plt.colorbar(sc, ax=ax, label='Deviant fraction (histogram method)')

    for r in records:
        ax.annotate(r['chr'], (r['bimodality_bc'], r['entropy']),
                    textcoords='offset points', xytext=(5, 3), fontsize=8)

    ax.axvline(0.555, color='gray', linestyle='--', linewidth=1,
               label='BC = 0.555 (bimodality threshold)')
    ax.set_xlabel("Bimodality coefficient (BC > 0.555 → bimodal)")
    ax.set_ylabel("Shannon entropy (bits)")
    ax.set_title("Chromosome shape: bimodality vs entropy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    PICKLE_PATH   = 'genome_wide_distances.pickle'
    IQR_MULT      = 1.5
    Z_THRESH      = 2.0
    FIXED_THRESH  = 0.24

    all_distances = load_distances(PICKLE_PATH)
    n_chrs = len(all_distances)

    # Build chromosome names: 1-22, X, Y
    chr_names = [str(i) for i in range(1, 23)] + ['X', 'Y']
    chr_names = chr_names[:n_chrs]

    # ── per-chromosome summary ────────────────────────────────────────────────
    records = [
        summarise(arr, name, IQR_MULT, Z_THRESH, FIXED_THRESH)
        for arr, name in zip(all_distances, chr_names)
    ]

    print("\nPer-chromosome intragenomic variation summary")
    print("=" * 120)
    print_summary_table(records)

    # ── genome-wide summary ───────────────────────────────────────────────────
    print_genome_wide(all_distances, chr_names, IQR_MULT, Z_THRESH, FIXED_THRESH)

    # ── plots ─────────────────────────────────────────────────────────────────
    plot_chromosome_histograms(
        all_distances, chr_names,
        fixed_thresh=FIXED_THRESH,
        save_path='intra_chr_histograms.png'
    )
    plot_deviant_fractions(
        records,
        save_path='intra_deviant_fractions.png'
    )
    plot_shape_metrics(
        records,
        save_path='intra_shape_metrics.png'
    )