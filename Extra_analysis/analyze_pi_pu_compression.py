"""
Analyze compression ratios of genomic segments overlapping pi/pu cytoband regions.

pi = centromere (acen), pu = heterochromatin/pericentromeric (gvar)

Usage:
    python analyze_pi_pu_compression.py

Outputs per chromosome:
  - List of matched segments with overlap info and compression ratios
  - Average compression ratio
  - 90th percentile of compression ratios
"""

import pickle
import numpy as np

SEGMENT_SIZE = 500_000  # bp per segment
CYTOBAND_FILE = "../Data/Human/bedfiles/cytobands.bed"
TARGET_STAIN_CODES = {"pi", "pu"}

PICKLE_FILES = [
    ("compress_search_results/chr1_mm20_sl12_w50000.pkl", "chr1"),
    ("compress_search_results/chrY_mm20_sl12_w50000.pkl", "chrY"),
]


def load_cytobands(bed_file):
    """Parse cytoband BED file into a dict keyed by chromosome."""
    cytobands = {}
    with open(bed_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            chrom = parts[0]
            start, end = int(parts[1]), int(parts[2])
            band_name, stain_code = parts[3], parts[4]
            cytobands.setdefault(chrom, []).append((start, end, band_name, stain_code))
    return cytobands


def find_pi_pu_segments(ratios, bands):
    """
    For each 500 kbp segment, check if it overlaps any pi/pu band.
    Returns list of (seg_index, seg_start, seg_end, band_name, stain_code, overlap_bp, ratio).
    """
    matched = []
    for i, ratio in enumerate(ratios):
        seg_start = i * SEGMENT_SIZE
        seg_end = (i + 1) * SEGMENT_SIZE
        for band_start, band_end, band_name, stain_code in bands:
            if stain_code in TARGET_STAIN_CODES:
                overlap_start = max(seg_start, band_start)
                overlap_end = min(seg_end, band_end)
                if overlap_start < overlap_end:
                    overlap_bp = overlap_end - overlap_start
                    matched.append(
                        (i, seg_start, seg_end, band_name, stain_code, overlap_bp, ratio)
                    )
                    break  # count each segment only once
    return matched


def analyze(pkl_file, chrom_key, cytobands):
    with open(pkl_file, "rb") as f:
        data = pickle.load(f)

    ratios = data["segment_ratios"]
    bands = cytobands[chrom_key]

    pi_pu_bands = [(s, e, name, code) for s, e, name, code in bands if code in TARGET_STAIN_CODES]
    matched = find_pi_pu_segments(ratios, bands)
    matched_ratios = np.array([m[6] for m in matched])

    print(f"{'=' * 60}")
    print(f"Chromosome: {chrom_key}")
    print(f"{'=' * 60}")

    print(f"\npi/pu bands in {chrom_key}:")
    for s, e, name, code in pi_pu_bands:
        print(f"  [{s:>12,} – {e:>12,}]  {name}  ({code})")

    print(f"\nMatched segments ({len(matched)}):")
    for seg_i, seg_s, seg_e, bname, bcode, olap, ratio in matched:
        print(
            f"  seg {seg_i:3d}  [{seg_s:>12,} – {seg_e:>12,}]"
            f"  band={bname} ({bcode})"
            f"  overlap={olap:>7,} bp"
            f"  ratio={ratio:.6f}"
        )

    if len(matched_ratios) > 0:
        print(f"\nSummary for pi/pu segments in {chrom_key}:")
        print(f"  Count:            {len(matched_ratios)}")
        print(f"  Average ratio:    {np.mean(matched_ratios):.6f}")
        print(f"  90th percentile:  {np.percentile(matched_ratios, 90):.6f}")
        print(f"  Min / Max:        {np.min(matched_ratios):.6f} / {np.max(matched_ratios):.6f}")
    else:
        print(f"\nNo pi/pu segments found for {chrom_key}.")

    print()
    return matched_ratios


def main():
    cytobands = load_cytobands(CYTOBAND_FILE)
    for pkl_file, chrom_key in PICKLE_FILES:
        analyze(pkl_file, chrom_key, cytobands)


if __name__ == "__main__":
    main()