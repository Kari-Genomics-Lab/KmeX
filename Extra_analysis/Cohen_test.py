import numpy as np
import pandas as pd
from scipy.stats import levene


def cohens_d_bf(a, b):
    """Cohen's d on the absolute deviations from the median (BF-transformed values)."""
    z_a = np.abs(a - np.median(a))
    z_b = np.abs(b - np.median(b))
    pooled_std = np.sqrt((z_a.var(ddof=1) * (len(z_a) - 1) + z_b.var(ddof=1) * (len(z_b) - 1))
                         / (len(z_a) + len(z_b) - 2))
    return (z_a.mean() - z_b.mean()) / pooled_std

human = pd.read_csv("Data/human_chr1.csv")["DSSIM_distance"]
bloated = pd.read_csv("Data/bloated_chr1.csv")["DSSIM_distance"]
human_chr21 = pd.read_csv("Data/human_chr21.csv")["DSSIM_distance"]
human_chr2 = pd.read_csv("Data/human_chr2.csv")["DSSIM_distance"]

stat, p = levene(human, bloated, center="median")
stat_2, p_2 = levene(human, human_chr21, center="median")
stat_3, p_3 = levene(human, human_chr2, center="median")

d1 = cohens_d_bf(human, bloated)
d2 = cohens_d_bf(human, human_chr21)
d3 = cohens_d_bf(human, human_chr2)

print(f"Brown-Forsythe test statistic on human chr1 and lungfish: {stat:.4f}")
print(f"p-value: {p:.4e}")
print(f"Cohen's d (on abs deviations from median): {d1:.4f}")

print(f"\nBrown-Forsythe test statistic on human chr1 and human chr21: {stat_2:.4f}")
print(f"p-value: {p_2:.4e}")
print(f"Cohen's d (on abs deviations from median): {d2:.4f}")

print(f"\nBrown-Forsythe test statistic on human chr1 and human chr2: {stat_3:.4f}")
print(f"p-value: {p_3:.4e}")
print(f"Cohen's d (on abs deviations from median): {d3:.4f}")



import numpy as np

def dispersion(distances):
    return np.mean(np.abs(distances - np.median(distances)))

print("Human Chr1:", dispersion(human))
print("Human Chr2:", dispersion(human_chr2))
print("Lungfish Chr1:", dispersion(bloated))

