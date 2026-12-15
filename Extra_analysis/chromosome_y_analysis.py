"""
Representative-segment (RepSeg) selection for human chromosome Y, run twice:

    1. "no_compression"   - plain RepSeg: centroid over all non-overlapping segments
    2. "with_compression" - RepSeg after excluding segments that contain 'N' or whose
                            compressed size is below the compression threshold

This mirrors ChromosomeRepresentativeSelection.get_representative(..., compress=False/True)
but recomputes everything from the FASTA file. It never reads the cached pickles
in outputs/cache_pickles, and it does not modify any existing module.

Outputs (in outputs/chromosome_y_analysis/<species>_chr<chr>_k<k>_len<len>_<metric>/):
    results.pickle                  everything (both configs, all segments, distance matrix)
    summary.json                    human-readable summary of both representatives
    segments_table.csv              per-segment info (start/end, cytoband, N count, GC,
                                    compressed size, excluded?, mean distance, distance to each rep)
    distance_matrix.npy             full pairwise FCGR distance matrix
    <config>/representative.fna     representative sequence (FASTA)
    <config>/fcgr.npy               raw FCGR matrix of the representative
    <config>/fcgr.png               FCGR image (asinh-scaled)
    distance_profile.png            distance of every segment to each representative

Usage:
    python chromosome_y_analysis.py
    python chromosome_y_analysis.py --kmer 6 --metric DSSIM --segment-length 500000
"""
import argparse
import csv
import json
import os
import pickle
import time

import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

from chaos_game_representation import CGR
from chromosomes_holder import ChromosomesHolder
from compress_dna import FastDNACompressor, compressed_size
from distances.distance_metrics import get_dist
from representative_selection import ChromosomeRepresentativeSelection

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Pipeline steps (fresh computation, no cache)
# ---------------------------------------------------------------------------
def build_segments(holder, chromosome, segment_length):
    """Same segmentation as ChromosomesHolder.get_chromosome_non_overlapping_segments."""
    segments = holder.get_chromosome_non_overlapping_segments(chromosome, segment_length)
    starts = [i * segment_length for i in range(len(segments['segments_sequences']))]
    return segments['segments_sequences'], segments['segments_information'], starts


def compute_fcgrs(sequences, kmer):
    return [CGR(seq, kmer).get_fcgr() for seq in tqdm(sequences, desc="FCGRs")]


def compute_distance_matrix(fcgrs, metric):
    n = len(fcgrs)
    dm = np.zeros((n, n))
    for i in tqdm(range(n), desc=f"Distance matrix ({metric})"):
        for j in range(i + 1):
            dm[i, j] = get_dist(fcgrs[i], fcgrs[j], dist_m=metric)
            dm[j, i] = dm[i, j]
    return dm


def compute_compression_info(sequences, kmer, segment_length, threshold):
    """Same rule as get_representative(compress=True), but each segment keeps its own record.

    A segment is excluded if it contains 'N', or if its compressed size is below the
    threshold. A segment with other non-ACGT characters makes the compressor raise
    ValueError; the original code would crash there, but this script records it and
    excludes the segment.
    """
    compressor = FastDNACompressor(min_match=kmer, seed_len=kmer, window=segment_length)
    exclude_indices, sizes, reasons = [], [], []
    for i, seq in enumerate(tqdm(sequences, desc="Compression")):
        if seq.count('N') > 0:
            exclude_indices.append(i)
            sizes.append(None)
            reasons.append("contains_N")
            continue
        try:
            size = compressed_size(compressor.compress(seq))
        except ValueError:
            exclude_indices.append(i)
            sizes.append(None)
            reasons.append("non_ACGT")
            continue
        sizes.append(size)
        if size < threshold:
            exclude_indices.append(i)
            reasons.append("low_compressed_size")
        else:
            reasons.append(None)
    return exclude_indices, sizes, reasons


def mean_distance_scores(distance_matrix, exclude_indices):
    """Score each candidate the same way find_centroid(mode='mean') does
    (nan-mean distance to the other *included* segments). Excluded segments get NaN."""
    n = distance_matrix.shape[0]
    mask = np.ones(n, dtype=bool)
    mask[list(exclude_indices)] = False
    scores = np.full(n, np.nan)
    sub = distance_matrix[mask][:, mask]
    with np.errstate(all='ignore'):
        scores[mask] = np.nanmean(sub, axis=1)
    return scores


# ---------------------------------------------------------------------------
# Info helpers
# ---------------------------------------------------------------------------
def sequence_stats(seq):
    s = seq.upper()
    n = len(s)
    counts = {b: s.count(b) for b in "ACGTN"}
    acgt = counts['A'] + counts['C'] + counts['G'] + counts['T']
    return {
        "length": n,
        "base_counts": counts,
        "other_chars": n - acgt - counts['N'],
        "n_fraction": counts['N'] / n if n else 0.0,
        "gc_content": (counts['G'] + counts['C']) / acgt if acgt else float('nan'),
        "lowercase_fraction": sum(c.islower() for c in seq) / n if n else 0.0,
    }


def annotation_to_dict(ann):
    if ann is None:
        return None
    return {"name": ann.name, "chr_name": ann.chr_name, "start": ann.start, "end": ann.end,
            "group": ann.group, "color": ann.color, "color_name": ann.color_name}


def build_representative_record(config, idx, sequences, annotations, starts, fcgrs, distance_matrix,
                                scores, exclude_indices, comp_sizes, args, chromosome_length):
    start = starts[idx]
    end = start + len(sequences[idx])
    valid_scores = scores[~np.isnan(scores)]
    dist_row = distance_matrix[idx]
    return {
        "config": config,
        "species": args.species,
        "chromosome": args.chromosome,
        "chromosome_length": chromosome_length,
        "index": int(idx),
        "start": int(start),                 # 0-based, inclusive
        "end": int(end),                     # 0-based, exclusive (Python slice)
        "start_1based": int(start) + 1,      # 1-based, inclusive (genome-browser style)
        "end_1based": int(end),              # 1-based, inclusive
        "relative_position": (start + end) / 2 / chromosome_length,
        "cytoband": annotation_to_dict(annotations[idx]),
        "kmer": args.kmer,
        "distance_metric": args.metric,
        "segment_length": args.segment_length,
        "mean_distance_score": float(scores[idx]),
        "rank_among_candidates": int(np.sum(valid_scores < scores[idx])) + 1,
        "num_segments_total": len(sequences),
        "num_candidates": int(len(valid_scores)),
        "num_excluded": len(exclude_indices),
        "excluded_indices": list(map(int, exclude_indices)),
        "compression_threshold": args.compression_threshold if config == "with_compression" else None,
        "compressed_size": comp_sizes[idx],
        "distance_to_all_segments": dist_row,
        "distance_to_all_stats": {
            "mean": float(np.nanmean(dist_row)), "median": float(np.nanmedian(dist_row)),
            "std": float(np.nanstd(dist_row)), "max": float(np.nanmax(dist_row)),
        },
        "sequence_stats": sequence_stats(sequences[idx]),
        "fcgr": fcgrs[idx],
        "fcgr_shape": tuple(np.asarray(fcgrs[idx]).shape),
        "fcgr_total_kmers": int(np.asarray(fcgrs[idx]).sum()),
        "sequence": sequences[idx],
    }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def save_fcgr_image(fcgr, path, title):
    arr = np.asarray(fcgr, dtype=float)
    plt.figure(figsize=(6, 6))
    plt.imshow(np.arcsinh(arr), cmap='gray_r', interpolation='nearest')
    plt.title(title, fontsize=9)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_fasta(seq, path, header, width=80):
    with open(path, 'w') as f:
        f.write(f">{header}\n")
        for i in range(0, len(seq), width):
            f.write(seq[i:i + width] + "\n")


def save_distance_profile(reps, out_path, chromosome):
    plt.figure(figsize=(12, 5))
    colors = {"no_compression": "red", "with_compression": "blue"}
    for config, rep in reps.items():
        plt.plot(rep["distance_to_all_segments"], marker='o', linestyle='-', markersize=3,
                 color=colors[config], label=f"{config} (rep idx {rep['index']})")
        plt.axvline(rep["index"], color=colors[config], linestyle='--', alpha=0.5)
    excluded = reps["with_compression"]["excluded_indices"]
    if excluded:
        plt.scatter(excluded, np.zeros(len(excluded)), marker='|', color='gray', s=80,
                    label="excluded by compression")
    plt.xlabel("Segment index")
    plt.ylabel("Distance to representative")
    plt.title(f"chr{chromosome}: distance of each segment to the representative")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def to_jsonable(rep):
    skip = {"fcgr", "sequence", "distance_to_all_segments"}
    return {k: v for k, v in rep.items() if k not in skip}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--species", default="Human")
    parser.add_argument("--chromosome", default="Y")
    parser.add_argument("--kmer", type=int, default=6)
    parser.add_argument("--metric", default="DSSIM")
    parser.add_argument("--segment-length", type=int, default=500_000)
    parser.add_argument("--compression-threshold", type=int, default=20000)
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "outputs", "chromosome_y_analysis"))
    args = parser.parse_args()

    run_dir = os.path.join(args.output_dir, f"{args.species}_chr{args.chromosome}_k{args.kmer}"
                                            f"_len{args.segment_length}_{args.metric}")
    os.makedirs(run_dir, exist_ok=True)
    t0 = time.time()

    # use_cache only means "keep the sequence in memory"; no pickle is read.
    holder = ChromosomesHolder(args.species, root_path='Data', use_cache=True)
    if args.chromosome not in holder.get_all_chromosomes_name():
        raise SystemExit(f"Chromosome '{args.chromosome}' not found. "
                         f"Available: {holder.get_all_chromosomes_name()}")
    chromosome_length = len(holder.get_chromosome_sequence(args.chromosome))
    print(f"chr{args.chromosome} length: {chromosome_length:,} bp")

    # 1) Segments, FCGRs and distance matrix (shared by both configs)
    sequences, annotations, starts = build_segments(holder, args.chromosome, args.segment_length)
    print(f"{len(sequences)} non-overlapping segments of {args.segment_length:,} bp")
    fcgrs = compute_fcgrs(sequences, args.kmer)
    distance_matrix = compute_distance_matrix(fcgrs, args.metric)

    # 2) Compression filter
    comp_excl, comp_sizes, comp_reasons = compute_compression_info(
        sequences, args.kmer, args.segment_length, args.compression_threshold)

    # 3) Run both configs
    configs = {"no_compression": [], "with_compression": comp_excl}
    reps = {}
    all_scores = {}
    for config, excl in configs.items():
        idx = ChromosomeRepresentativeSelection.find_centroid(distance_matrix, exclude_indices=excl or None)
        scores = mean_distance_scores(distance_matrix, excl)
        all_scores[config] = scores
        reps[config] = build_representative_record(config, int(idx), sequences, annotations, starts, fcgrs,
                                                   distance_matrix, scores, excl, comp_sizes, args,
                                                   chromosome_length)

    # 4) Compare the two representatives
    a, b = reps["no_compression"], reps["with_compression"]
    comparison = {
        "same_segment": a["index"] == b["index"],
        "index_difference": b["index"] - a["index"],
        "start_difference_bp": b["start"] - a["start"],
        "fcgr_distance_between_reps": float(distance_matrix[a["index"], b["index"]]),
        "no_compression_rep_excluded_by_compression": a["index"] in comp_excl,
        "no_compression_rep_exclusion_reason": comp_reasons[a["index"]],
    }

    # 5) Save
    for config, rep in reps.items():
        cdir = os.path.join(run_dir, config)
        os.makedirs(cdir, exist_ok=True)
        np.save(os.path.join(cdir, "fcgr.npy"), np.asarray(rep["fcgr"]))
        header = (f"{args.species}_chr{args.chromosome}:{rep['start_1based']}-{rep['end_1based']} "
                  f"index={rep['index']} config={config} k={args.kmer} metric={args.metric}")
        save_fasta(rep["sequence"], os.path.join(cdir, "representative.fna"), header)
        save_fcgr_image(rep["fcgr"], os.path.join(cdir, "fcgr.png"),
                        f"chr{args.chromosome} {config}\n{rep['start']:,}-{rep['end']:,} (idx {rep['index']})")

    np.save(os.path.join(run_dir, "distance_matrix.npy"), distance_matrix)
    save_distance_profile(reps, os.path.join(run_dir, "distance_profile.png"), args.chromosome)

    with open(os.path.join(run_dir, "segments_table.csv"), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["index", "start", "end", "cytoband", "cytoband_color", "n_count", "gc_content",
                    "compressed_size", "excluded_by_compression", "exclusion_reason",
                    "mean_dist_no_compression", "mean_dist_with_compression",
                    "dist_to_rep_no_compression", "dist_to_rep_with_compression"])
        for i, seq in enumerate(sequences):
            st = sequence_stats(seq)
            ann = annotations[i]
            w.writerow([i, starts[i], starts[i] + len(seq),
                        ann.name if ann else "", ann.color_name if ann else "",
                        st["base_counts"]["N"], f"{st['gc_content']:.4f}",
                        comp_sizes[i] if comp_sizes[i] is not None else "",
                        i in comp_excl, comp_reasons[i] or "",
                        f"{all_scores['no_compression'][i]:.6f}",
                        "" if np.isnan(all_scores['with_compression'][i])
                        else f"{all_scores['with_compression'][i]:.6f}",
                        f"{distance_matrix[i, a['index']]:.6f}", f"{distance_matrix[i, b['index']]:.6f}"])

    params = {"species": args.species, "chromosome": args.chromosome, "kmer": args.kmer,
              "distance_metric": args.metric, "segment_length": args.segment_length,
              "compression_threshold": args.compression_threshold,
              "compressor": {"min_match": args.kmer, "seed_len": args.kmer, "window": args.segment_length},
              "centroid_mode": "mean", "chromosome_length": chromosome_length,
              "num_segments": len(sequences), "runtime_seconds": round(time.time() - t0, 1)}

    with open(os.path.join(run_dir, "summary.json"), 'w') as f:
        json.dump({"parameters": params, "comparison": comparison,
                   "representatives": {c: to_jsonable(r) for c, r in reps.items()}}, f, indent=2, default=str)

    with open(os.path.join(run_dir, "results.pickle"), 'wb') as f:
        pickle.dump({"parameters": params, "comparison": comparison, "representatives": reps,
                     "segments": {"sequences": sequences, "starts": starts, "annotations": annotations},
                     "fcgrs": fcgrs, "distance_matrix": distance_matrix,
                     "compression": {"exclude_indices": comp_excl, "compressed_sizes": comp_sizes,
                                     "reasons": comp_reasons},
                     "mean_distance_scores": all_scores}, f)

    # 6) Console report
    print("\n" + "=" * 70)
    for config, rep in reps.items():
        cb = rep["cytoband"]["name"] if rep["cytoband"] else "n/a"
        print(f"[{config}] index={rep['index']}  start={rep['start']:,}  end={rep['end']:,}  "
              f"cytoband={cb}  mean_dist={rep['mean_distance_score']:.4f}  "
              f"candidates={rep['num_candidates']}/{rep['num_segments_total']}")
    print(f"Same segment: {comparison['same_segment']}  |  "
          f"distance between reps: {comparison['fcgr_distance_between_reps']:.4f}")
    print(f"Excluded by compression: {len(comp_excl)} segments")
    print(f"Saved to: {run_dir}  ({params['runtime_seconds']} s)")


if __name__ == '__main__':
    main()

