"""
Apply SBS4_GRCh38 mutation signature to a chromosome sequence.

Usage example:
    mutated = apply_signature_mutations(
        fasta_path="Data/Human/chromosomes/chr1.fna",
        n_mutations=100,
        start=0,           # optional: slice start (default: full chromosome)
        end=1_000_000,     # optional: slice end
        seed=42
    )
"""

import re
import random
import numpy as np
from pathlib import Path

from tqdm import tqdm

from chaos_game_representation import CGR
from distances.distance_metrics import get_dist


# ---------------------------------------------------------------------------
# Signature loading
# ---------------------------------------------------------------------------

def load_sbs_signature(prob_path: str, column: str = "SBS4_GRCh38") -> dict:
    """
    Parse prob.txt and return {mutation_label: probability} for the given column.
    Mutation labels have the form  X[Y>Z]W  (e.g. 'A[C>A]A').
    """
    probs = {}
    with open(prob_path) as fh:
        header = fh.readline().rstrip().split("\t")
        try:
            col_idx = header.index(column)
        except ValueError:
            raise ValueError(f"Column '{column}' not found. Available: {header}")
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) <= col_idx:
                continue
            label = parts[0]          # e.g. "A[C>A]A"
            prob = float(parts[col_idx])
            probs[label] = prob

    # Normalise (should already sum to ~1, but be safe)
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


# ---------------------------------------------------------------------------
# FASTA loading
# ---------------------------------------------------------------------------

def read_fasta(fasta_path: str) -> str:
    """Read the first sequence record from a FASTA file, uppercased."""
    seq_parts = []
    with open(fasta_path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if seq_parts:   # stop after first record
                    break
            else:
                seq_parts.append(line.upper())
    return "".join(seq_parts)


# ---------------------------------------------------------------------------
# Mutation helpers
# ---------------------------------------------------------------------------

# Regex to parse  X[Y>Z]W
_MUT_RE = re.compile(r"([ACGT])\[([ACGT])>([ACGT])\]([ACGT])")


def _parse_mutation(label: str):
    """Return (flank5, ref, alt, flank3) for a label like 'A[C>A]G'."""
    m = _MUT_RE.fullmatch(label)
    if not m:
        raise ValueError(f"Cannot parse mutation label: {label}")
    return m.group(1), m.group(2), m.group(3), m.group(4)


def _find_all_positions(seq: str, flank5: str, ref: str, flank3: str) -> list:
    """
    Return all indices i (1-based interior) such that
    seq[i-1] == flank5, seq[i] == ref, seq[i+1] == flank3.
    """
    target = flank5 + ref + flank3
    positions = []
    start = 0
    while True:
        idx = seq.find(target, start)
        if idx == -1:
            break
        positions.append(idx + 1)   # index of the ref base (middle)
        start = idx + 1
    return positions


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def apply_signature_mutations(
    fasta_path: str = None,
    n_mutations: int = 0,
    prob_path: str = "prob.txt",
    signature_column: str = "SBS4_GRCh38",
    start: int = None,
    end: int = None,
    seed: int = None,
    seq: str = None,
) -> tuple[str, list[dict]]:
    """
    Load a chromosome, apply `n_mutations` random mutations drawn from the
    SBS4_GRCh38 signature, and return the mutated sequence together with a
    log of applied mutations.

    Parameters
    ----------
    fasta_path : str
        Path to the chromosome FASTA file.
    n_mutations : int
        Number of mutations to apply.
    prob_path : str
        Path to prob.txt (default: 'prob.txt' next to this script).
    signature_column : str
        Column name to use from prob.txt (default: 'SBS4_GRCh38').
    start : int, optional
        Start position (0-based, inclusive) for the subsequence window.
    end : int, optional
        End position (0-based, exclusive) for the subsequence window.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    mutated_seq : str
        The sequence with mutations applied.
    mutation_log : list of dict
        One entry per applied mutation with keys:
        'position' (0-based in the window), 'context', 'ref', 'alt'.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Load signature
    signature = load_sbs_signature(prob_path, signature_column)
    labels = list(signature.keys())
    weights = np.array([signature[l] for l in labels])

    # Load sequence
    if seq is None:
        seq = read_fasta(fasta_path)
    if start is not None or end is not None:
        s = start if start is not None else 0
        e = end if end is not None else len(seq)
        seq = seq[s:e]

    # Strip positions with ambiguous bases from mutation candidates by working
    # on a mutable list so we can apply changes one at a time.
    seq_list = list(seq)
    mutation_log: list[dict] = []
    applied = 0
    max_attempts = n_mutations * 50   # guard against infinite loops on degenerate seqs

    for attempt in range(max_attempts):
        if applied >= n_mutations:
            break

        # Sample a mutation type from the signature
        chosen_label = np.random.choice(labels, p=weights)
        flank5, ref, alt, flank3 = _parse_mutation(chosen_label)

        # Find all candidate positions in the current (already mutated) sequence
        current_seq = "".join(seq_list)
        positions = _find_all_positions(current_seq, flank5, ref, flank3)

        if not positions:
            continue   # no site for this mutation type; try again

        pos = random.choice(positions)   # pos is the index of the ref base
        seq_list[pos] = alt
        mutation_log.append({
            "position": pos,          # 0-based index within the window
            "context": chosen_label,  # e.g. "C[C>A]A"
            "ref": ref,
            "alt": alt,
        })
        applied += 1

    if applied < n_mutations:
        import warnings
        warnings.warn(
            f"Only {applied}/{n_mutations} mutations could be placed after "
            f"{max_attempts} attempts (sequence may be too short or have few "
            f"valid trinucleotide contexts)."
        )

    return "".join(seq_list), mutation_log


# ---------------------------------------------------------------------------
# Validation tests  (run with:  python apply_mutations.py --test)
# ---------------------------------------------------------------------------

def _run_tests():
    import tempfile, os

    ok = "\033[32mPASS\033[0m"
    fail = "\033[31mFAIL\033[0m"
    results: list[bool] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        status = ok if condition else fail
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        results.append(condition)

    def _write_fasta(raw_seq: str) -> str:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".fa", delete=False)
        f.write(">test\n" + raw_seq + "\n")
        f.close()
        return f.name

    def _write_single_prob(label: str, column: str = "SBS4_GRCh38") -> str:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
        f.write(f"\t{column}\n{label}\t1.0\n")
        f.close()
        return f.name

    def _mutate(fasta: str, prob_txt: str, n_mut: int, seed: int = 0,
                start: int = None, end: int = None) -> tuple[str, list[dict]]:
        result: tuple[str, list[dict]] = apply_signature_mutations(
            fasta, n_mutations=n_mut, prob_path=prob_txt, seed=seed, start=start, end=end)
        return result

    print("\n=== Running validation tests ===\n")

    # ------------------------------------------------------------------
    # 1. load_sbs_signature: correct column extracted, sums to 1
    # ------------------------------------------------------------------
    print("1. load_sbs_signature")
    prob_file = _write_single_prob("A[C>A]A")
    sig = load_sbs_signature(prob_file, "SBS4_GRCh38")
    check("single entry loads correctly", list(sig.keys()) == ["A[C>A]A"])
    check("probabilities sum to 1.0", abs(sum(sig.values()) - 1.0) < 1e-9)
    os.unlink(prob_file)

    prob_file2 = _write_single_prob("A[C>A]A", column="OTHER")
    try:
        load_sbs_signature(prob_file2, "MISSING_COL")
        check("missing column raises ValueError", False)
    except ValueError:
        check("missing column raises ValueError", True)
    os.unlink(prob_file2)

    # ------------------------------------------------------------------
    # 2. read_fasta: uppercased, header stripped
    # ------------------------------------------------------------------
    print("\n2. read_fasta")
    fa = _write_fasta("acgtACGT")
    loaded = read_fasta(fa)
    check("sequence is uppercased", loaded == "ACGTACGT")
    check("header line excluded", ">" not in loaded)
    os.unlink(fa)

    # ------------------------------------------------------------------
    # 3. _find_all_positions: overlapping matches found correctly
    # ------------------------------------------------------------------
    print("\n3. _find_all_positions")
    positions = _find_all_positions("ACACA", "A", "C", "A")
    check("finds position 1 (ACA at 0-2)", 1 in positions)
    check("finds position 3 (ACA at 2-4)", 3 in positions)
    check("no false positives (only 2 hits)", len(positions) == 2)
    check("empty when context absent", _find_all_positions("AAAA", "C", "G", "T") == [])

    # ------------------------------------------------------------------
    # 4. apply_signature_mutations: correct mutation count and length
    # ------------------------------------------------------------------
    print("\n4. apply_signature_mutations — mutation count")
    fa = _write_fasta("ACA" * 200)
    prob = _write_single_prob("A[C>A]A")
    mutated4, log4 = _mutate(fa, prob, n_mut=10)
    check("exactly 10 mutations in log", len(log4) == 10)
    check("mutated sequence same length as original", len(mutated4) == 600)
    os.unlink(fa); os.unlink(prob)

    # ------------------------------------------------------------------
    # 5. apply_signature_mutations: correct base substitution
    # ------------------------------------------------------------------
    print("\n5. apply_signature_mutations — correct substitution")
    original5 = "NNNACANNNN"
    fa = _write_fasta(original5)
    prob = _write_single_prob("A[C>A]A")
    mutated5, log5 = _mutate(fa, prob, n_mut=1)
    check("ref base was C", log5[0]["ref"] == "C")
    check("alt base is A", log5[0]["alt"] == "A")
    check("substitution present in mutated sequence", mutated5[log5[0]["position"]] == "A")
    check("exactly one base changed",
          sum(a != b for a, b in zip(original5, mutated5)) == 1)
    os.unlink(fa); os.unlink(prob)

    # ------------------------------------------------------------------
    # 6. apply_signature_mutations: start/end window slicing
    # ------------------------------------------------------------------
    print("\n6. apply_signature_mutations — start/end window")
    fa = _write_fasta("NNNNN" + "ACA" * 50 + "NNNNN")
    prob = _write_single_prob("A[C>A]A")
    mutated6, log6 = _mutate(fa, prob, n_mut=5, start=5, end=155)
    check("output length matches window size", len(mutated6) == 150)
    check("5 mutations applied within window", len(log6) == 5)
    os.unlink(fa); os.unlink(prob)

    # ------------------------------------------------------------------
    # 7. apply_signature_mutations: seed reproducibility
    # ------------------------------------------------------------------
    print("\n7. apply_signature_mutations — seed reproducibility")
    fa = _write_fasta("ACGT" * 500)
    prob = _write_single_prob("A[C>A]A")
    m1, l1 = _mutate(fa, prob, n_mut=5, seed=99)
    m2, l2 = _mutate(fa, prob, n_mut=5, seed=99)
    check("same seed produces identical mutated sequence", m1 == m2)
    check("same seed produces identical mutation log",
          [e["position"] for e in l1] == [e["position"] for e in l2])
    os.unlink(fa); os.unlink(prob)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    passed = sum(results)
    total = len(results)
    print(f"\n{'='*40}")
    print(f"Results: {passed}/{total} checks passed")
    if passed < total:
        raise SystemExit(1)

# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    start = 35_000_000
    lengths = [10_000, 20_000, 50_000, 100_000, 500_000, 1_000_000]
    k_mer = 6

    # if len(sys.argv) > 1 and sys.argv[1] == "--test":
    #     _run_tests()
    # else:
    fasta = sys.argv[1] if len(sys.argv) > 1 else "Data/Human/chromosomes-ch38/NC_00000111 Homo sapiens chromosome 1, GRCh38p14 Primary Assembly.fna"

    for l in lengths:
        end = start + l

        least_mutation = np.inf
        for j in tqdm(range(50, max(int(l*0.8), 50000), 100)):
            n = j

            mutated, log = apply_signature_mutations(
                fasta_path=fasta,
                n_mutations=n,
                start=start,
                end=end,
                seed=42,
            )

            # print(f"Applied {len(log)} mutations to a 1 Mbp window of {Path(fasta).name}")
            # print("First 10 mutations:")
            # for entry in log[:10]:
            #     print(f"  pos={entry['position']:>7}  {entry['context']}  {entry['ref']}→{entry['alt']}")
            #
            # out_path = "mutated_output.fa"
            # with open(out_path, "w") as fh:
            #     fh.write(f">mutated_{Path(fasta).stem}_n{n}\n")
            #     for i in range(0, len(mutated), 60):
            #         fh.write(mutated[i:i+60] + "\n")
            # print(f"\nMutated sequence written to {out_path}")

            # --- FCGR + DSSIM comparison ---

            original_seq = read_fasta(fasta)[start:end]
            #print(f"\nComputing FCGR (k={k_mer}) for original and mutated sequences...")
            fcgr_original = np.array(CGR(original_seq, k_mer).get_fcgr(), dtype=float)
            fcgr_mutated  = np.array(CGR(mutated,       k_mer).get_fcgr(), dtype=float)
            dssim = get_dist(fcgr_original, fcgr_mutated, dist_m="DSSIM")
            if dssim > 0.2:
                least_mutation = j
                print(f"\n=== ALERT: High DSSIM distance detected! ===")
                print(f"Length is {l}, mutations applied: {n}")
                print(f"DSSIM distance (original vs mutated, {n} mutations): {dssim:.6f}  <-- HIGH")
                break
            #print(f"DSSIM distance (original vs mutated, {n} mutations): {dssim:.6f}")

        print(f"\nFinished length {l} with up to {least_mutation} mutations (DSSIM ≤ 0.2).")