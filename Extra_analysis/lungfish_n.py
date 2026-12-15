import os
import numpy as np

from representative_selection import ChromosomeRepresentativeSelection

SPECIE = 'Lungfish'
KMER = 6
SEGMENT_LENGTH = 500_000
DIST_M = 'DSSIM'
N_VALUES = [30, 50, 100, 200, 300, 400, 500]
NUM_RUNS = 5

CHR_FILE = os.path.join(os.path.dirname(__file__), 'Data', 'Lungfish', 'chromosomes', 'Lungfish-chr1.fa')
chromosome_name = '1'

selector = ChromosomeRepresentativeSelection(SPECIE, KMER, DIST_M, segment_length=SEGMENT_LENGTH)
# Override the path so the exact file is used regardless of directory iteration order
selector.chromosomes_holder._chromosomes_path[chromosome_name] = CHR_FILE
selector.chromosomes_holder._chromosome_sequence_cache.clear()

print(f"Running on chromosome: {chromosome_name} ({CHR_FILE})")

# Pre-compute FCGRs of all non-overlapping segments (cached after first run)
fcgrs = selector.get_fcgrs_of_segments(chromosome_name)
print(f"Number of segments: {len(fcgrs)}\n")

print(f"{'n':>6}  {'mean DSSIM':>12}  {'std DSSIM':>12}  (over {NUM_RUNS} runs)")
print("-" * 46)
for n in N_VALUES:
    run_means = []
    for _ in range(NUM_RUNS):
        rep = selector.get_approximate_representative(chromosome_name, random_sequences_number=n)
        distances = selector.get_distance_from_representative(chromosome_name, rep)
        run_means.append(float(np.mean(distances)))
    print(f"{n:>6}  {np.mean(run_means):>12.6f}  {np.std(run_means):>12.6f}")