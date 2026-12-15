"""
Benchmark execution time and peak memory of the Representative Comparison analysis
(cgr_diff.py, tab 3, aRepSeg branch) on a single chromosome.

Mirrors the GUI code path: the chromosome is compared against its own approximate
representative (aRepSeg). The all-vs-all segment distance matrix used only for the MDS
plot is NOT computed.

Steps timed:
  1. Sequence loading               (cgr_diff._read_fasta)
  2. Representative selection       (aRepSeg: random candidates, N/compression filter,
                                     FCGR, pairwise DSSIM, IQR outlier removal)
  3. Segment comparison             (FCGR of every non-overlapping segment + distance to
                                     the representative)

Peak memory = maximum resident set size of the process reached by the end of each step
(resource.getrusage ru_maxrss), so it is cumulative over the steps.

Usage:
  python benchmark_performance.py --fasta Data/Human/chromosomes/Human-chr1.fna --n 30
"""
import argparse
import json
import random
import resource
import sys
import time

import numpy as np

from chaos_game_representation import CGR
from compress_dna import FastDNACompressor, compressed_size
from distances.distance_metrics import get_dist
from representative_selection import ChromosomeRepresentativeSelection


def peak_rss_gb():
    """Peak memory of this process in GB (decimal).

    On macOS, ru_maxrss under-reports because the kernel compresses idle pages (a long DNA
    string compresses very well), so the lifetime maximum *physical footprint* is used instead
    (same quantity as Activity Monitor's "Memory"; includes compressed pages).
    """
    if sys.platform == "darwin":
        import ctypes
        import os
        buf = (ctypes.c_uint64 * 64)()
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:  # RUSAGE_INFO_V4
            return buf[2 + 28] / 1e9  # ri_lifetime_max_phys_footprint (after 16-byte uuid)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def read_fasta(file_path):
    # Identical to cgr_diff.App._read_fasta
    sequence = ""
    record_count = 0
    file_name = "unknown"
    with open(file_path) as file:
        for line in file:
            line = line.strip()
            if line.startswith(">"):
                record_count += 1
                if record_count > 1:
                    raise ValueError("FASTA contains multiple records; expected exactly one.")
                file_name = (line[1:].split()[0] or "unknown")
            else:
                sequence += line
    return file_name, sequence


def arepseg(ref_seq, seg_size, n_samples, k, dist_m, log):
    # Identical logic to the aRepSeg branch of cgr_diff.App.t3_run
    n_ref_segments = len(ref_seq) // seg_size
    random_seqs = []
    avgs = None
    iteration = 0
    drawn = 0
    _compressor = FastDNACompressor()
    while len(random_seqs) < n_samples:
        iteration += 1
        needed = n_samples - len(random_seqs)
        for _ in range(needed):
            drawn += 1
            rand_idx = random.randint(0, n_ref_segments - 1)
            seg = ref_seq[rand_idx * seg_size:(rand_idx + 1) * seg_size]
            if 'N' in seg.upper():
                continue
            tokens = _compressor.compress(seg)
            if compressed_size(tokens) / len(seg) < 0.04:
                continue
            fcgr = CGR(seg, k).get_fcgr()
            random_seqs.append({'idx': rand_idx, 'fcgr': fcgr})

        n_seqs = len(random_seqs)
        ref_dist_matrix = np.zeros((n_seqs, n_seqs))
        for i in range(n_seqs):
            for j in range(i + 1):
                ref_dist_matrix[i, j] = get_dist(random_seqs[i]['fcgr'], random_seqs[j]['fcgr'], dist_m=dist_m)
                ref_dist_matrix[j, i] = ref_dist_matrix[i, j]

        avgs = np.mean(ref_dist_matrix, axis=1)
        outlier_indices = ChromosomeRepresentativeSelection.get_outliers_index_iqr(avgs)
        random_seqs = [item for idx, item in enumerate(random_seqs) if idx not in outlier_indices]
        log(f"  aRepSeg iter {iteration}: {n_seqs} candidates, dropped {len(outlier_indices)} outliers")

    rep = random_seqs[np.argmin(avgs)]
    return rep, iteration, drawn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--n", type=int, required=True, help="aRepSeg number of candidates")
    ap.add_argument("--seg", type=int, default=500_000)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--dist", default="DSSIM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    def log(msg):
        print(msg, flush=True)

    res = {"fasta": args.fasta, "n_candidates": args.n, "segment_length": args.seg,
           "k": args.k, "distance": args.dist, "seed": args.seed, "steps": {}}
    t_total = time.perf_counter()

    # 1. Loading
    t0 = time.perf_counter()
    _, seq = read_fasta(args.fasta)
    res["sequence_length"] = len(seq)
    res["steps"]["loading"] = {"time_s": time.perf_counter() - t0, "peak_gb": peak_rss_gb()}
    log(f"Loaded {len(seq):,} bp: {res['steps']['loading']}")

    # 2. Representative selection (aRepSeg)
    t0 = time.perf_counter()
    rep, iters, drawn = arepseg(seq, args.seg, args.n, args.k, args.dist, log)
    res["steps"]["representative"] = {"time_s": time.perf_counter() - t0, "peak_gb": peak_rss_gb(),
                                      "iterations": iters, "segments_drawn": drawn,
                                      "rep_index": rep['idx']}
    log(f"Representative: {res['steps']['representative']}")

    # 3. Segment comparison (same as t3_run without the all-vs-all matrix)
    t0 = time.perf_counter()
    im1 = rep['fcgr']
    n_segments = len(seq) // args.seg
    fcgrs_dict = {"ref": {"fcgr": im1}}
    distances = np.zeros(n_segments)
    for i in range(n_segments):
        im2 = CGR(seq[i * args.seg:(i + 1) * args.seg], args.k).get_fcgr()
        diff = im2 - im1
        distances[i] = get_dist(im1, im2, dist_m=args.dist)
        fcgrs_dict[i] = {"fcgr": im2, "diff": diff, "distance": distances[i]}
        if (i + 1) % 500 == 0:
            log(f"  segment {i + 1}/{n_segments}  elapsed {time.perf_counter() - t0:.0f}s")
    res["n_segments"] = n_segments
    res["steps"]["comparison"] = {"time_s": time.perf_counter() - t0, "peak_gb": peak_rss_gb()}
    log(f"Comparison: {res['steps']['comparison']}")

    res["total"] = {"time_s": time.perf_counter() - t_total, "peak_gb": peak_rss_gb()}
    log(f"Total: {res['total']}")

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
