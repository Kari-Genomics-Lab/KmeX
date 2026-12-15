"""
Hyperparameter search for FastDNACompressor on Human chr1 and chrY.

Controllable hyperparameters:
  --min_match     : list of minimum match lengths to try
  --seed_len      : list of seed lengths to try
  --window        : list of window sizes to try
  --segment_len   : bp of each chromosome to use (default: 500_000)
  --segment_start : start position in the chromosome (default: 0)
  --chromosomes   : which chromosomes to test (default: chr1 chrY)

Example:
  python compress_search.py \
      --min_match 10 20 30 \
      --seed_len 8 12 \
      --window 10000 50000 \
      --segment_len 200000
"""

import argparse
import itertools
import os
import pickle
import time

from tqdm import tqdm

from chromosomes_holder import ChromosomesHolder
from compress_dna import FastDNACompressor, compressed_size


def run_search(sequences: dict, param_grid: dict) -> list[dict]:
    """
    Run all hyperparameter combinations on each sequence.

    Returns a list of result dicts sorted by compression ratio.
    """
    keys = ["min_match", "seed_len", "window"]
    combos = list(itertools.product(
        param_grid["min_match"],
        param_grid["seed_len"],
        param_grid["window"],
    ))

    results = []
    total = len(combos) * len(sequences)
    done = 0

    for min_match, seed_len, window in combos:
        if seed_len > min_match:
            # Invalid combination — skip silently
            done += len(sequences)
            continue

        for chr_name, seq in sequences.items():
            done += 1
            tag = f"[{done}/{total}] min_match={min_match} seed_len={seed_len} window={window} chr={chr_name}"
            print(f"  {tag} ...", end="", flush=True)

            t0 = time.perf_counter()
            comp = FastDNACompressor(
                min_match=min_match,
                seed_len=seed_len,
                window=window,
            )
            tokens = comp.compress(seq)
            elapsed = time.perf_counter() - t0

            orig = len(seq)
            csize = compressed_size(tokens)
            ratio = csize / orig

            print(f"  ratio={ratio:.4f}  ({elapsed:.1f}s)")
            results.append({
                "chr": chr_name,
                "min_match": min_match,
                "seed_len": seed_len,
                "window": window,
                "original_len": orig,
                "compressed_size": csize,
                "ratio": ratio,
                "elapsed_s": round(elapsed, 2),
            })

    return sorted(results, key=lambda r: r["ratio"])


def print_table(results: list[dict]) -> None:
    header = (
        f"{'chr':<8} {'min_match':>9} {'seed_len':>8} {'window':>8} "
        f"{'orig_len':>10} {'comp_size':>10} {'ratio':>7} {'time(s)':>8}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['chr']:<8} {r['min_match']:>9} {r['seed_len']:>8} {r['window']:>8} "
            f"{r['original_len']:>10} {r['compressed_size']:>10} {r['ratio']:>7.4f} {r['elapsed_s']:>8.1f}"
        )
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="FastDNACompressor hyperparameter search")
    parser.add_argument("--min_match", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--seed_len", type=int, nargs="+", default=[3, 6, 9, 12, 15])
    parser.add_argument("--window", type=int, nargs="+", default=[5_000, 10_000, 50_000, 100_000])
    parser.add_argument("--segment_len", type=int, default=500_000,
                        help="Number of bp to read from each chromosome (default: 500000)")
    parser.add_argument("--segment_start", type=int, default=0,
                        help="Start position in chromosome (default: 0)")
    parser.add_argument("--chromosomes", type=str, nargs="+", default=["1", "Y"])
    args = parser.parse_args()

    print(f"Loading Human chromosomes: {args.chromosomes}")
    holder = ChromosomesHolder("Human")

    sequences = {}
    for chr_name in args.chromosomes:
        full_seq = holder.get_chromosome_sequence(chr_name)
        start = args.segment_start
        end = min(start + args.segment_len, len(full_seq))
        seg = full_seq[start:end].upper()
        sequences[chr_name] = seg
        print(f"  {chr_name}: using {len(seg):,} bp (from pos {start})")

    param_grid = {
        "min_match": args.min_match,
        "seed_len": args.seed_len,
        "window": args.window,
    }
    print(f"\nParam grid: {param_grid}")
    print(f"Total combinations (before pruning): "
          f"{len(args.min_match) * len(args.seed_len) * len(args.window) * len(sequences)}\n")

    results = run_search(sequences, param_grid)
    print_table(results)

    # Best per chromosome
    print("\nBest ratio per chromosome:")
    for chr_name in args.chromosomes:
        best = next((r for r in results if r["chr"] == chr_name), None)
        if best:
            print(
                f"  {chr_name}: ratio={best['ratio']:.4f}  "
                f"min_match={best['min_match']} seed_len={best['seed_len']} window={best['window']}"
            )


def search():
    min_match_values = [10, 20, 30]
    seed_len_values = [3, 6, 9, 12, 15]
    window_values = [5_000, 10_000, 50_000, 100_000]
    chr_names = ["1", "Y"]

    segment_len = 500_000
    output_dir = "compress_search_results"
    os.makedirs(output_dir, exist_ok=True)

    holder = ChromosomesHolder("Human")

    valid_combos = [
        (mm, sl, w)
        for mm in min_match_values
        for sl in seed_len_values
        for w in window_values
        if sl <= mm
    ]

    # Each combo × chr gets its own file:
    #   compress_search_results/chr{name}_mm{mm}_sl{sl}_w{w}.pkl
    def pkl_path(chr_name, mm, sl, w):
        return os.path.join(output_dir, f"chr{chr_name}_mm{mm}_sl{sl}_w{w}.pkl")

    for chr_name in chr_names:
        full_seq = holder.get_chromosome_sequence(chr_name)
        n = len(full_seq)
        segments = [full_seq[i:i + segment_len] for i in range(0, n - segment_len + 1, segment_len)]
        print(f"\nchr={chr_name}  total_len={n:,}  num_segments={len(segments)}")

        combo_bar = tqdm(valid_combos, desc=f"chr{chr_name} combos", unit="combo")
        for mm, sl, w in combo_bar:
            path = pkl_path(chr_name, mm, sl, w)
            if os.path.exists(path):
                combo_bar.set_postfix(min_match=mm, seed_len=sl, window=w, status="skip")
                continue
            combo_bar.set_postfix(min_match=mm, seed_len=sl, window=w)

            seg_ratios = []
            seg_tokens = []

            for seg in tqdm(segments, desc=f"  segments", unit="seg", leave=False):
                comp = FastDNACompressor(min_match=mm, seed_len=sl, window=w)
                toks = comp.compress(seg)
                seg_ratios.append(compressed_size(toks) / segment_len)
                seg_tokens.append(toks)

            avg_ratio = sum(seg_ratios) / len(seg_ratios)
            with open(path, "wb") as f:
                pickle.dump({
                    "chr": chr_name,
                    "min_match": mm, "seed_len": sl, "window": w,
                    "segment_ratios": seg_ratios,
                    "avg_ratio": avg_ratio,
                    "tokens_per_segment": seg_tokens,
                }, f)

    print(f"\nDone. Results saved to {output_dir}/")


if __name__ == '__main__':
    # search()
    results_dir = "compress_search_results"

    rows = []
    for fname in tqdm(sorted(os.listdir(results_dir))):
        if not fname.endswith(".pkl"):
            continue
        path = os.path.join(results_dir, fname)
        with open(path, "rb") as f:
            data = pickle.load(f)
        rows.append({
            "file": fname,
            "chr": data["chr"],
            "min_match": data["min_match"],
            "seed_len": data["seed_len"],
            "window": data["window"],
            "avg_ratio": data["avg_ratio"],
        })

    # Report per chromosome
    chr_names = sorted(set(r["chr"] for r in rows))
    header = f"{'min_match':>9} {'seed_len':>8} {'window':>8} {'avg_ratio':>10}"
    sep = "-" * len(header)

    for chr_name in chr_names:
        chr_rows = sorted([r for r in rows if r["chr"] == chr_name],
                          key=lambda r: r["avg_ratio"])
        print(f"\n{'='*40}")
        print(f"  Chromosome {chr_name}  ({len(chr_rows)} combos)")
        print(f"{'='*40}")
        print(header)
        print(sep)
        for r in chr_rows:
            print(f"{r['min_match']:>9} {r['seed_len']:>8} {r['window']:>8} {r['avg_ratio']:>10.6f}")
        print(sep)
        best = chr_rows[0]
        print(f"  Best → avg_ratio={best['avg_ratio']:.6f}  "
              f"min_match={best['min_match']}  seed_len={best['seed_len']}  window={best['window']}")
