import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import interp1d


# ── helpers (copied from rep_comp.py) ────────────────────────────────────────

def load_distances(pickle_path):
    with open(pickle_path, 'rb') as f:
        return pickle.load(f)


def pool_all_segments(genome_wide_distances):
    return np.concatenate(genome_wide_distances)


def normalize_profile(distance_array, n_points=100):
    x_orig = np.linspace(0, 1, len(distance_array))
    x_new = np.linspace(0, 1, n_points)
    return interp1d(x_orig, distance_array, kind='linear')(x_new)


# ── per-species metrics ───────────────────────────────────────────────────────

def _zscore(arr):
    return (arr - arr.mean()) / (arr.std() + 1e-12)


def ks_similarity(distances_human, distances_species):
    """
    1 - KS statistic between z-scored pooled distributions (values < 0.5).
    Z-scoring removes absolute scale differences between species.
    """
    pooled_h = pool_all_segments(distances_human)
    pooled_s = pool_all_segments(distances_species)
    # pooled_h = _zscore(pooled_h[pooled_h < 0.5])
    # pooled_s = _zscore(pooled_s[pooled_s < 0.5])
    return 1.0 - stats.ks_2samp(pooled_h, pooled_s).statistic


def top3_mean_correlation(distances_human, distances_species, n_points=100):
    """
    For each human chromosome find its best-matching species chromosome
    by Pearson r of normalized profiles.  Return the mean of the top-3
    best-match r values across all human chromosomes.
    """
    best_r_per_human_chr = []
    for arr_h in distances_human:
        profile_h = normalize_profile(arr_h, n_points)
        best = -np.inf
        for arr_s in distances_species:
            profile_s = normalize_profile(arr_s, n_points)
            r, _ = stats.pearsonr(profile_h, profile_s)
            if r > best:
                best = r
        best_r_per_human_chr.append(best)

    top3 = sorted(best_r_per_human_chr, reverse=True)[:3]
    return float(np.mean(top3))


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Species that DON'T need [:-1] trimming (no sex chromosome in pickle).
    no_trim = {'Dog', 'Cat', 'Chicken', 'Zebrafish', 'Maize', "Bee", "Beetle", "Arabidopsis thaliana"}

    # All species to compare against Human.
    # Add or remove entries here as pickles become available.
    species_list = [
        'Chimp',
        'Gorilla',
        # 'Mouse',
        'Dog',
        # 'Cat',
        # 'Chicken',
        'Zebrafish',
        'Fruitfly',
        'Maize',
        'Orangutan',
        'Arabidopsis thaliana',
        'Bee',
        'Beetle',
        # 'Rat',
        'Lizard',
    ]

    distances_human = load_distances('genome_wide_distances.pickle')[:-1]

    results = {}   # species -> (ks_sim, top3_corr)

    for species in species_list:
        path = f'genome_wide_distances_{species}.pickle'
        try:
            distances_s = load_distances(path)
            if species not in no_trim:
                distances_s = distances_s[:-1]
            if species == 'Fruitfly':
                # remove chromosome 4 which is very small and has weird profiles
                distances_s = distances_s[:-1]
        except FileNotFoundError:
            print(f"  [SKIP] {species}: pickle not found at {path}")
            continue

        ks_sim = ks_similarity(distances_human, distances_s)
        t3_corr = top3_mean_correlation(distances_human, distances_s)
        results[species] = (ks_sim, t3_corr)
        print(f"  {species:<12}  ks-sim={ks_sim:.4f}  top3-corr={t3_corr:.4f}")

    if not results:
        print("No species computed — check pickle paths.")
    else:
        # ── scatter plot ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(8, 6))

        for species, (ks_sim, t3_corr) in results.items():
            ax.scatter(ks_sim, t3_corr, s=80, zorder=3)
            ax.annotate(species, (ks_sim, t3_corr),
                        textcoords='offset points', xytext=(6, 4), fontsize=9)

        ax.set_xlabel("KS similarity to Human\n(1 − KS statistic, z-scored distributions, values < 0.5)")
        ax.set_ylabel("Mean top-3 profile correlation with Human\n(best-match Pearson r per human chromosome)")
        ax.set_title("Species vs Human: distributional similarity vs profile correlation")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('species_comparison.png', dpi=150)
        print("\nSaved: species_comparison.png")
        plt.show()
        plt.close()