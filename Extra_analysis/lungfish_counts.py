import csv
import collections

FASTA_PATH = "Data/Lungfish/chromosomes/Lungfish-chr1.fa"
K_MERS = [3, 6, 9]


def read_fasta_sequence(path):
    seq_parts = []
    with open(path, "r") as f:
        for line in f:
            if not line.startswith(">"):
                seq_parts.append(line.strip().upper())
    return "".join(seq_parts)


def count_kmers(seq, k):
    counts = collections.Counter()
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if "N" not in kmer:
            counts[kmer] += 1
    return counts


def write_csv(counts, k):
    out_path = f"lungfish_chr1_{k}mer_counts.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kmer", "count"])
        for kmer, count in sorted(counts.items()):
            writer.writerow([kmer, count])
    print(f"Wrote {len(counts)} {k}-mers to {out_path}")


if __name__ == "__main__":
    # print(f"Reading {FASTA_PATH}...")
    # seq = read_fasta_sequence(FASTA_PATH)
    # print(f"Sequence length: {len(seq):,} bp")
    #
    # for k in K_MERS:
    #     print(f"Counting {k}-mers...")
    #     counts = count_kmers(seq, k)
    #     write_csv(counts, k)
    #
    # print("Done.")

    # # A code to count the number of occurrences
    # rows = []
    # with open('Data/Lungfish/lungfish_chr1_9mer_counts.csv') as f:
    #     reader = csv.DictReader(f)
    #     for row in reader:
    #         rows.append((row['kmer'], int(row['count'])))
    #
    # rows.sort(key=lambda x: x[1], reverse=True)
    #
    # print('Top 5 most frequent:')
    # for kmer, count in rows[:5]:
    #     print(f'  {kmer}: {count:,}')
    #
    # print('\nTop 5 least frequent:')
    # for kmer, count in rows[-5:]:
    #     print(f'  {kmer}: {count:,}')
    #
    # counts = [c for _, c in rows]
    # avg = sum(counts) / len(counts)
    #
    # above = sum(1 for c in counts if c > avg)
    # below = sum(1 for c in counts if c < avg)
    #
    # print(f'Total k-mers:  {len(counts)}')
    # print(f'Average count: {avg:,.2f}')
    # print(f'Above average: {above}')
    # print(f'Below average: {below}')

    '''Crop lungfish'''
    import sys

    INPUT = "Data/Lungfish/chromosomes/Lungfish-chr1.fa"
    OUTPUT = "Data/Lungfish/chromosomes/Lungfish-chr1-100M-middle.fa"
    CROP_SIZE = 100_000_000

    # Pass 1: count total sequence length
    print("Pass 1: counting total sequence length...")
    total_len = 0
    with open(INPUT) as f:
        for line in f:
            if not line.startswith(">"):
                total_len += len(line.strip())

    print(f"Total sequence length: {total_len:,} bp")

    if total_len < CROP_SIZE:
        sys.exit(f"Sequence is shorter than {CROP_SIZE:,} bp")

    start = (total_len - CROP_SIZE) // 2
    end = start + CROP_SIZE
    print(f"Extracting positions {start:,} to {end:,} (0-based)")

    # Pass 2: extract the middle region
    print("Pass 2: extracting middle region...")
    with open(INPUT) as fin, open(OUTPUT, "w") as fout:
        fout.write(f">chr1_200M_middle\n")
        pos = 0
        collected = 0
        buffer = []

        for line in fin:
            if line.startswith(">"):
                continue

            bases = line.strip()
            line_start = pos
            line_end = pos + len(bases)

            if line_end > start and line_start < end:
                # Clamp to [start, end)
                s = max(0, start - line_start)
                e = min(len(bases), end - line_start)
                chunk = bases[s:e]
                buffer.append(chunk)
                collected += len(chunk)

                # Write in 60-char lines
                joined = "".join(buffer)
                while len(joined) >= 60:
                    fout.write(joined[:60] + "\n")
                    joined = joined[60:]
                buffer = [joined] if joined else []

            pos = line_end
            if pos >= end:
                break

        # Write remaining bases
        if buffer:
            remainder = "".join(buffer)
            for i in range(0, len(remainder), 60):
                fout.write(remainder[i:i + 60] + "\n")

    print(f"Done. Wrote {collected:,} bp to {OUTPUT}")
