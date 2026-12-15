"""
Distance between the chromosome Y representative and the representatives of every
other chromosome, under two matched settings:

    no_compression   - every chromosome's RepSeg is chosen without the compression filter
    with_compression - every chromosome's RepSeg is chosen after excluding segments with 'N'
                       or with compressed size < threshold (same rule as chromosome_y_analysis.py)

Every chromosome is processed from its FASTA file with the same steps as chromosome_y_analysis.py
(segments -> FCGRs -> pairwise distance matrix -> compression filter -> find_centroid).
The pipeline cache in outputs/cache_pickles is never read or written.

This script's own per-chromosome results are saved in <run_dir>/per_chromosome/ so an interrupted
run can resume. Pass --fresh to ignore them and recompute everything.

Outputs (outputs/chromosome_y_vs_others/<species>_k<k>_len<len>_<metric>/):
    per_chromosome/chr<c>.pickle         both representatives of chromosome c (+ scores, exclusions)
    representatives.csv                 one row per (config, chromosome): index, start, end, band, ...
    y_vs_others.csv                      distance from the Y rep to each other rep, both configs
    rep_distance_matrix_<config>.npy/csv distance matrix between all representatives
    rep_distance_heatmap.png             heatmaps of both rep-to-rep matrices
    y_vs_others.png                      bar plot of Y-to-other distances, both configs
    summary.json                         averages and parameters
    results.pickle                       everything above, including the representatives' FCGRs
"""
import argparse
import csv
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from matplotlib import pyplot as plt

from chromosome_y_analysis import (build_segments, compute_fcgrs, compute_distance_matrix,
                                   compute_compression_info, mean_distance_scores, sequence_stats,
                                   annotation_to_dict)
from chromosomes_holder import ChromosomesHolder
from distances.distance_metrics import get_dist
from representative_selection import ChromosomeRepresentativeSelection

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
CONFIGS = ("no_compression", "with_compression")


def process_chromosome(species, chromosome, kmer, metric, segment_length, threshold, out_path):
    """Run both configs for one chromosome and save the result. Runs in a worker process."""
    t0 = time.time()
    holder = ChromosomesHolder(species, root_path='Data', use_cache=True)
    chrom_len = len(holder.get_chromosome_sequence(chromosome))
    sequences, annotations, starts = build_segments(holder, chromosome, segment_length)
    fcgrs = compute_fcgrs(sequences, kmer)
    dm = compute_distance_matrix(fcgrs, metric)
    excl, sizes, reasons = compute_compression_info(sequences, kmer, segment_length, threshold)

    reps = {}
    for config, ex in (("no_compression", []), ("with_compression", excl)):
        if len(ex) >= len(sequences):
            reps[config] = None  # every segment excluded; no representative possible
            continue
        idx = int(ChromosomeRepresentativeSelection.find_centroid(dm, exclude_indices=ex or None))
        scores = mean_distance_scores(dm, ex)
        seq = sequences[idx]
        reps[config] = {
            "config": config, "chromosome": chromosome, "index": idx,
            "start": starts[idx], "end": starts[idx] + len(seq),
            "start_1based": starts[idx] + 1, "end_1based": starts[idx] + len(seq),
            "cytoband": annotation_to_dict(annotations[idx]),
            "mean_distance_score": float(scores[idx]),
            "num_candidates": int(np.sum(~np.isnan(scores))),
            "num_excluded": len(ex),
            "compressed_size": sizes[idx],
            "sequence_stats": sequence_stats(seq),
            "fcgr": np.asarray(fcgrs[idx]),
            "sequence": seq,
        }

    result = {"chromosome": chromosome, "chromosome_length": chrom_len, "num_segments": len(sequences),
              "representatives": reps, "excluded_indices": excl, "exclusion_reasons": reasons,
              "compressed_sizes": sizes, "runtime_seconds": round(time.time() - t0, 1)}
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    return chromosome, result["runtime_seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--species", default="Human")
    p.add_argument("--target", default="Y", help="chromosome compared against all others")
    p.add_argument("--kmer", type=int, default=6)
    p.add_argument("--metric", default="DSSIM")
    p.add_argument("--segment-length", type=int, default=500_000)
    p.add_argument("--compression-threshold", type=int, default=20000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fresh", action="store_true", help="ignore this script's saved per-chromosome results")
    p.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "outputs", "chromosome_y_vs_others"))
    args = p.parse_args()

    run_dir = os.path.join(args.output_dir, f"{args.species}_k{args.kmer}_len{args.segment_length}_{args.metric}"
                                            f"_thr{args.compression_threshold}")
    per_dir = os.path.join(run_dir, "per_chromosome")
    os.makedirs(per_dir, exist_ok=True)
    t0 = time.time()

    chromosomes = ChromosomesHolder(args.species, root_path='Data').get_all_chromosomes_name()
    if args.target not in chromosomes:
        raise SystemExit(f"Target chromosome {args.target} not in {chromosomes}")
    print(f"Chromosomes: {chromosomes}")

    # 1) Per-chromosome representatives (parallel; largest first for better load balance)
    paths = {c: os.path.join(per_dir, f"chr{c}.pickle") for c in chromosomes}
    todo = [c for c in chromosomes if args.fresh or not os.path.exists(paths[c])]
    sizes = {c: os.path.getsize(ChromosomesHolder(args.species)._chromosomes_path[c]) for c in todo}
    todo.sort(key=lambda c: -sizes[c])
    print(f"To compute: {todo}  (reusing {len(chromosomes) - len(todo)} from {per_dir})")
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_chromosome, args.species, c, args.kmer, args.metric,
                              args.segment_length, args.compression_threshold, paths[c]) for c in todo]
            for k, fut in enumerate(as_completed(futs), 1):
                c, secs = fut.result()
                print(f"[{k}/{len(todo)}] chr{c} done in {secs:.0f}s  (elapsed {time.time() - t0:.0f}s)",
                      flush=True)

    per_chr = {}
    for c in chromosomes:
        with open(paths[c], 'rb') as f:
            per_chr[c] = pickle.load(f)

    # 2) Rep-to-rep distance matrices and Y-vs-others, per config
    summary = {"parameters": vars(args) | {"chromosomes": chromosomes}, "configs": {}}
    rep_dms, y_rows = {}, {}
    for config in CONFIGS:
        names = [c for c in chromosomes if per_chr[c]["representatives"][config] is not None]
        fc = [per_chr[c]["representatives"][config]["fcgr"] for c in names]
        n = len(names)
        dm = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1):
                dm[i, j] = dm[j, i] = get_dist(fc[i], fc[j], dist_m=args.metric)
        rep_dms[config] = (names, dm)

        t = names.index(args.target)
        others = [i for i in range(n) if i != t]
        y_d = dm[t, others]
        y_rows[config] = {names[i]: float(dm[t, i]) for i in others}

        # context: the average distance from each non-target rep to the other non-target reps
        non_t = np.array(others)
        sub = dm[np.ix_(non_t, non_t)]
        other_means = {names[i]: float(sub[k][np.arange(len(non_t)) != k].mean()) for k, i in enumerate(non_t)}

        summary["configs"][config] = {
            "target_rep": {k: v for k, v in per_chr[args.target]["representatives"][config].items()
                           if k not in ("fcgr", "sequence")},
            "mean_distance_target_to_others": float(y_d.mean()),
            "median_distance_target_to_others": float(np.median(y_d)),
            "std_distance_target_to_others": float(y_d.std()),
            "min": {"chromosome": names[others[int(y_d.argmin())]], "distance": float(y_d.min())},
            "max": {"chromosome": names[others[int(y_d.argmax())]], "distance": float(y_d.max())},
            "num_other_chromosomes": len(others),
            "mean_distance_among_non_target_reps": float(sub[np.triu_indices(len(non_t), 1)].mean()),
            "per_chromosome_mean_distance_to_other_non_target_reps": other_means,
            "chromosomes_without_rep": [c for c in chromosomes if c not in names],
        }
        np.save(os.path.join(run_dir, f"rep_distance_matrix_{config}.npy"), dm)
        with open(os.path.join(run_dir, f"rep_distance_matrix_{config}.csv"), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow([""] + [f"chr{c}" for c in names])
            for i, c in enumerate(names):
                w.writerow([f"chr{c}"] + [f"{v:.6f}" for v in dm[i]])

    # 3) Tables
    with open(os.path.join(run_dir, "representatives.csv"), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["config", "chromosome", "chromosome_length", "num_segments", "num_excluded", "index",
                    "start", "end", "cytoband", "cytoband_color", "mean_distance_score", "compressed_size",
                    "gc_content", "n_count"])
        for config in CONFIGS:
            for c in chromosomes:
                r = per_chr[c]["representatives"][config]
                if r is None:
                    w.writerow([config, c, per_chr[c]["chromosome_length"], per_chr[c]["num_segments"],
                                len(per_chr[c]["excluded_indices"])] + [""] * 9)
                    continue
                cb = r["cytoband"] or {}
                w.writerow([config, c, per_chr[c]["chromosome_length"], per_chr[c]["num_segments"],
                            r["num_excluded"], r["index"], r["start"], r["end"], cb.get("name", ""),
                            cb.get("color_name", ""), f"{r['mean_distance_score']:.6f}",
                            r["compressed_size"] if r["compressed_size"] is not None else "",
                            f"{r['sequence_stats']['gc_content']:.4f}", r["sequence_stats"]["base_counts"]["N"]])

    others_all = [c for c in chromosomes if c != args.target]
    with open(os.path.join(run_dir, "y_vs_others.csv"), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["chromosome"] + [f"dist_to_chr{args.target}_{c}" for c in CONFIGS])
        for c in others_all:
            w.writerow([c] + [f"{y_rows[cfg][c]:.6f}" if c in y_rows[cfg] else "" for cfg in CONFIGS])

    # 4) Plots
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, config in zip(axes, CONFIGS):
        names, dm = rep_dms[config]
        im = ax.imshow(dm, cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(f"{config}: {args.metric} between representatives")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "rep_distance_heatmap.png"), dpi=200)
    plt.close()

    x = np.arange(len(others_all))
    plt.figure(figsize=(14, 5))
    for k, (config, color) in enumerate(zip(CONFIGS, ("red", "blue"))):
        vals = [y_rows[config].get(c, np.nan) for c in others_all]
        m = summary["configs"][config]["mean_distance_target_to_others"]
        plt.bar(x + (k - 0.5) * 0.4, vals, width=0.4, color=color, alpha=0.75, label=f"{config} (mean {m:.3f})")
        plt.axhline(m, color=color, linestyle='--', linewidth=1)
    plt.xticks(x, [f"chr{c}" for c in others_all], rotation=45)
    plt.ylabel(f"{args.metric} to chr{args.target} representative")
    plt.title(f"chr{args.target} representative vs. other chromosomes' representatives")
    plt.legend()
    plt.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "y_vs_others.png"), dpi=200)
    plt.close()

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    with open(os.path.join(run_dir, "results.pickle"), 'wb') as f:
        pickle.dump({"summary": summary, "y_vs_others": y_rows,
                     "rep_distance_matrices": rep_dms,
                     "representatives": {c: per_chr[c]["representatives"] for c in chromosomes}}, f)

    # 5) Report
    print("\n" + "=" * 70)
    for config in CONFIGS:
        s = summary["configs"][config]
        tr = s["target_rep"]
        print(f"[{config}] chr{args.target} rep idx {tr['index']} ({tr['start']:,}-{tr['end']:,})")
        print(f"   mean {args.metric} to the other {s['num_other_chromosomes']} reps: "
              f"{s['mean_distance_target_to_others']:.4f}  (median {s['median_distance_target_to_others']:.4f}, "
              f"std {s['std_distance_target_to_others']:.4f})")
        print(f"   closest chr{s['min']['chromosome']} {s['min']['distance']:.4f} | "
              f"farthest chr{s['max']['chromosome']} {s['max']['distance']:.4f}")
        print(f"   for reference, mean distance among the non-target reps: "
              f"{s['mean_distance_among_non_target_reps']:.4f}")
    print(f"Saved to {run_dir}  ({summary['runtime_seconds']:.0f}s)")


if __name__ == '__main__':
    main()
