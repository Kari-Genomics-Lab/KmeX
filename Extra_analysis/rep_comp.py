import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import interp1d


def load_genome_wide_distances(pickle_path):
    with open(pickle_path, 'rb') as f:
        return pickle.load(f)


def pool_all_segments(genome_wide_distances):
    """Flatten all chromosome distance arrays into one array."""
    return np.concatenate([arr for arr in genome_wide_distances])


def plot_distribution_comparison(distances_a, distances_b, label_a, label_b, save_path=None):
    """
    Compare the overall intragenomic distance distributions between two species.
    Uses KDE plots and reports a KS test.
    """
    pooled_a = pool_all_segments(distances_a)
    pooled_b = pool_all_segments(distances_b)

    ks_stat, p_value = stats.ks_2samp(pooled_a, pooled_b)

    fig, ax = plt.subplots(figsize=(8, 5))

    all_values = np.concatenate([pooled_a, pooled_b])
    bins = np.linspace(all_values.min(), all_values.max(), 80)

    for pooled, label, color in [(pooled_a, label_a, 'steelblue'), (pooled_b, label_b, 'tomato')]:
        ax.hist(pooled, bins=bins, alpha=0.5, color=color,
                label=f"{label} (n={len(pooled):,})", edgecolor='none')
        ax.axvline(np.mean(pooled), color=color, linestyle='--', linewidth=1.5, alpha=0.8)

    ax.set_xlabel("DSSIM distance from genome-wide representative")
    ax.set_ylabel("Count")
    ax.set_title(f"Intragenomic variation distribution\nKS stat={ks_stat:.4f}, p={p_value:.2e}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

    print(f"\n--- Distribution comparison: {label_a} vs {label_b} ---")
    print(f"  {label_a}: mean={np.mean(pooled_a):.4f}, std={np.std(pooled_a):.4f}, "
          f"median={np.median(pooled_a):.4f}")
    print(f"  {label_b}: mean={np.mean(pooled_b):.4f}, std={np.std(pooled_b):.4f}, "
          f"median={np.median(pooled_b):.4f}")
    print(f"  KS statistic: {ks_stat:.4f}, p-value: {p_value:.2e}")
    return ks_stat, p_value


def plot_per_chromosome_means(distances_a, distances_b, chr_names_a, chr_names_b,
                              label_a, label_b, save_path=None):
    """
    Plot mean distance per chromosome for both species side by side.
    Useful for spotting which chromosomes drive differences.
    """
    means_a = [np.mean(arr) for arr in distances_a]
    stds_a = [np.std(arr) for arr in distances_a]
    means_b = [np.mean(arr) for arr in distances_b]
    stds_b = [np.std(arr) for arr in distances_b]

    n_a, n_b = len(means_a), len(means_b)
    x_a = np.arange(n_a)
    x_b = np.arange(n_b)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    for ax, means, stds, x, chr_names, label, color in [
        (axes[0], means_a, stds_a, x_a, chr_names_a, label_a, 'steelblue'),
        (axes[1], means_b, stds_b, x_b, chr_names_b, label_b, 'tomato'),
    ]:
        ax.bar(x, means, yerr=stds, capsize=3, color=color, alpha=0.75, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(chr_names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel("Mean DSSIM distance")
        ax.set_title(f"{label} — per-chromosome mean ± std")
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def normalize_profile(distance_array, n_points=100):
    """Interpolate a chromosome distance array to a fixed number of points."""
    x_original = np.linspace(0, 1, len(distance_array))
    x_new = np.linspace(0, 1, n_points)
    interpolator = interp1d(x_original, distance_array, kind='linear')
    return interpolator(x_new)


def compute_chromosome_similarity_matrix(distances_a, distances_b, metric='combined',
                                         n_points=100):
    """
    Compute an (n_a x n_b) similarity matrix for all pairs of chromosomes.

    metric='ks'        : 1 - KS statistic (distributional similarity, no positional info)
    metric='correlation': Pearson r of normalized positional profiles, clipped to [0, 1]
    metric='combined'  : mean of the two above — rewards pairs that are similar both
                         in overall variation level AND in spatial pattern (strongest
                         signal for true homologs)

    Returns a 2D numpy array where entry [i, j] is the similarity between
    chromosome i of species A and chromosome j of species B.
    """
    n_a, n_b = len(distances_a), len(distances_b)
    sim_matrix = np.zeros((n_a, n_b))

    for i, arr_a in enumerate(distances_a):
        profile_a = normalize_profile(arr_a, n_points)
        for j, arr_b in enumerate(distances_b):
            profile_b = normalize_profile(arr_b, n_points)

            ks_sim = 1.0 - stats.ks_2samp(arr_a, arr_b).statistic
            r, _ = stats.pearsonr(profile_a, profile_b)
            corr_sim = float(np.clip(r, 0, 1))   # negative r → 0 (no homology signal)

            if metric == 'ks':
                sim_matrix[i, j] = ks_sim
            elif metric == 'correlation':
                sim_matrix[i, j] = corr_sim
            elif metric == 'combined':
                sim_matrix[i, j] = 0.5 * ks_sim + 0.5 * corr_sim
            else:
                raise ValueError(f"Unknown metric: {metric}")

    return sim_matrix


def plot_chromosome_similarity_heatmap(distances_a, distances_b,
                                       chr_names_a, chr_names_b,
                                       label_a, label_b,
                                       metric='ks', min_similarity=0.5, save_path=None):
    """
    Plot a heatmap of all-vs-all chromosome similarity.
    The best match for each chromosome of species A appears as the brightest
    cell in that row — this reveals homologs without prior knowledge.

    min_similarity: pairs whose best-match score falls below this threshold are
                    considered unmatched and excluded from the returned list.
                    They are still shown in the heatmap but flagged in the printout.
    """
    sim = compute_chromosome_similarity_matrix(distances_a, distances_b, metric=metric)

    fig, ax = plt.subplots(figsize=(max(8, len(chr_names_b) * 0.55),
                                    max(6, len(chr_names_a) * 0.55)))
    im = ax.imshow(sim, aspect='auto', cmap='viridis',
                   vmin=sim.min(), vmax=sim.max())
    label_map = {
        'ks': 'Similarity (1 − KS stat)',
        'correlation': 'Similarity (Pearson r, clipped to [0,1])',
        'combined': 'Similarity (0.5·KS + 0.5·correlation)',
    }
    plt.colorbar(im, ax=ax, label=label_map.get(metric, metric))

    ax.set_xticks(range(len(chr_names_b)))
    ax.set_xticklabels(chr_names_b, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(chr_names_a)))
    ax.set_yticklabels(chr_names_a, fontsize=8)
    ax.set_xlabel(f"{label_b} chromosomes")
    ax.set_ylabel(f"{label_a} chromosomes")
    ax.set_title(f"Chromosome similarity: {label_a} vs {label_b}\n"
                 f"(metric: {metric}, brighter = more similar, threshold={min_similarity})")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

    print(f"\n--- Best-match pairs ({label_a} -> {label_b}, metric={metric}, "
          f"threshold={min_similarity}) ---")
    matched, unmatched = [], []
    for i, name_a in enumerate(chr_names_a):
        best_j = int(np.argmax(sim[i]))
        score = sim[i, best_j]
        if score >= min_similarity:
            matched.append((name_a, chr_names_b[best_j], score))
            print(f"  {label_a} chr {name_a:>4} -> {label_b} chr {chr_names_b[best_j]:>4}  "
                  f"similarity={score:.4f}")
        else:
            unmatched.append(name_a)
            print(f"  {label_a} chr {name_a:>4} -> {label_b} chr {chr_names_b[best_j]:>4}  "
                  f"similarity={score:.4f}  [DROPPED — below threshold]")

    if unmatched:
        print(f"\n  Dropped {len(unmatched)} chromosome(s) with no proper match: "
              f"{', '.join(unmatched)}")
    print(f"  Matched: {len(matched)} / {len(chr_names_a)} chromosomes")

    return sim, matched


def plot_profile_comparison(distances_a, distances_b,
                            chr_names_a, chr_names_b,
                            label_a, label_b,
                            pairs, n_points=100, min_r=0.0, save_path=None):
    """
    Given a list of (name_a, name_b) chromosome pairs (e.g. best-match pairs
    from the heatmap), plot their normalized distance profiles side by side
    and report Pearson r.

    Use this AFTER identifying homologs via plot_chromosome_similarity_heatmap.
    """
    chr_index_a = {name: i for i, name in enumerate(chr_names_a)}
    chr_index_b = {name: i for i, name in enumerate(chr_names_b)}

    n_pairs = len(pairs)
    ncols = 4
    nrows = (n_pairs + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.array(axes).flatten() if n_pairs > 1 else [axes]

    x = np.linspace(0, 1, n_points)
    correlations = []
    mses = []

    for idx, (name_a, name_b) in enumerate(pairs):
        ax = axes[idx]
        profile_a = normalize_profile(distances_a[chr_index_a[name_a]], n_points)
        profile_b = normalize_profile(distances_b[chr_index_b[name_b]], n_points)

        r, _ = stats.pearsonr(profile_a, profile_b)
        mse = float(np.mean((profile_a - profile_b) ** 2))
        correlations.append(r)
        mses.append(mse)

        ax.plot(x, profile_a, color='steelblue', linewidth=1.2, label=label_a)
        ax.plot(x, profile_b, color='tomato', linewidth=1.2, label=label_b)
        ax.set_title(f"{name_a} / {name_b}  r={r:.2f}  MSE={mse:.4f}", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.grid(True, alpha=0.2)
        if idx == 0:
            ax.legend(fontsize=7)

    for ax in axes[n_pairs:]:
        ax.set_visible(False)

    plt.suptitle(f"Normalized distance profiles: {label_a} vs {label_b}", y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

    print(f"\n--- Profile correlations & MSE (min_r={min_r}) ---")
    included_r, included_mse = [], []
    for (name_a, name_b), r, mse in zip(pairs, correlations, mses):
        if r >= min_r:
            print(f"  {label_a} chr {name_a} / {label_b} chr {name_b}: r = {r:.4f}  MSE = {mse:.4f}")
            included_r.append(r)
            included_mse.append(mse)
        else:
            print(f"  {label_a} chr {name_a} / {label_b} chr {name_b}: r = {r:.4f}  MSE = {mse:.4f}  "
                  f"[EXCLUDED from mean]")
    if included_r:
        print(f"  Mean r   = {np.mean(included_r):.4f}  "
              f"(over {len(included_r)}/{len(correlations)} pairs)")
        print(f"  Mean MSE = {np.mean(included_mse):.4f}  "
              f"(over {len(included_mse)}/{len(correlations)} pairs)")
    else:
        print(f"  Mean r / MSE = N/A (all pairs excluded)")
    high_r = sum(r >= 0.75 for r in correlations)
    print(f"  Pairs with r >= 0.75: {high_r}/{len(correlations)}")

    return correlations


if __name__ == '__main__':
    # --- Load pickles ---
    # Each pickle is a list of 1D numpy arrays (one per chromosome).
    # Each array: DSSIM distances of 500kb segments from the genome-wide representative.

    species_a = 'Human'
    species_b = 'Maize'

    distances_a = load_genome_wide_distances(f'genome_wide_distances.pickle')[:-1]
    if species_b == 'Dog' or species_b == 'Cat' or species_b == 'Chicken' or species_b == 'Zebrafish':
        distances_b = load_genome_wide_distances(f'genome_wide_distances_{species_b}.pickle')
    else:
        distances_b = load_genome_wide_distances(f'genome_wide_distances_{species_b}.pickle')[:-1]

    # Chromosome names in the order they appear in the pickle.
    # Adjust these lists to match whatever get_all_chromosomes_name() returned for each species.
    chr_names_a = [str(i) for i in range(1, len(distances_a) + 1)]
    chr_names_b = [str(i) for i in range(1, len(distances_b) + 1)]

    # --- 1. Overall distribution comparison ---
    plot_distribution_comparison(
        distances_a, distances_b,
        label_a=species_a, label_b=species_b,
        save_path=f'dist_comparison_{species_a}_vs_{species_b}.png'
    )

    # # --- 2. Per-chromosome mean distances ---
    # plot_per_chromosome_means(
    #     distances_a, distances_b,
    #     chr_names_a, chr_names_b,
    #     label_a=species_a, label_b=species_b,
    #     save_path=f'per_chr_means_{species_a}_vs_{species_b}.png'
    # )

    # --- 3. All-vs-all chromosome similarity heatmap ---
    # Compares every chromosome of species A against every chromosome of species B
    # using KS distance between their distance distributions.
    # The brightest cell in each row = best distributional match (likely homolog).
    sim_matrix, matched_pairs = plot_chromosome_similarity_heatmap(
        distances_a, distances_b,
        chr_names_a, chr_names_b,
        label_a=species_a, label_b=species_b,
        metric='combined',
        min_similarity=0.5,   # tune this: pairs below this score are excluded from mean
        save_path=f'chr_similarity_{species_a}_vs_{species_b}.png'
    )

    # --- 4. Profile comparison on matched pairs only ---
    # Chromosomes with no proper match (below min_similarity) are already excluded.
    # The mean correlation reported will only reflect genuine homolog candidates.
    best_pair_names = [(name_a, name_b) for name_a, name_b, _ in matched_pairs]
    plot_profile_comparison(
        distances_a, distances_b,
        chr_names_a, chr_names_b,
        label_a=species_a, label_b=species_b,
        pairs=best_pair_names,
        n_points=100,
        min_r=0.4,   # pairs with r below this are excluded from the mean
        save_path=f'profile_correlation_{species_a}_vs_{species_b}.png'
    )