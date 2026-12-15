# import os
# import re
#
# input_dir = "Data/bloated"
# output_file = "Data/bloated/chr1.fa"
#
# # Collect and sort files numerically by the trailing index
# fa_files = [f for f in os.listdir(input_dir) if re.match(r"chr_1_\d+\.fa$", f)]
# fa_files.sort(key=lambda f: int(re.search(r"chr_1_(\d+)\.fa", f).group(1)))
#
# print(f"Concatenating {len(fa_files)} files: {fa_files}")
#
# combined_seq = []
# for fname in fa_files:
#     path = os.path.join(input_dir, fname)
#     with open(path) as fh:
#         for line in fh:
#             if not line.startswith(">"):
#                 combined_seq.append(line.strip())
#
# full_seq = "".join(combined_seq)
# print(f"Total sequence length: {len(full_seq):,} bp")
#
# with open(output_file, "w") as out:
#     out.write(">chr1\n")
#     for i in range(0, len(full_seq), 70):
#         out.write(full_seq[i:i + 70] + "\n")
#
# print(f"Written to {output_file}")

import pickle

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from PIL import Image

from cgr_diff import FCGRNormalizer
from chaos_game_representation import CGR
from chromosomes_holder import ChromosomesHolder

if __name__ == '__main__':
    # # specie = "bloated"
    # # genome = ChromosomesHolder(specie)
    # # seq = genome.get_chromosome_sequence("1")
    # #
    # # print(f"Chromosome 1 length: {len(seq):,} bp")
    # #
    # # # Create a CGR object for k=3
    # # length = 10_000_000
    # # k = 6
    # # seq = seq[:length]  # Use the first 500,000 bases for testing
    # # fcgr = CGR(seq, k_mer=k).get_fcgr()
    # #
    # # # plot fcgr
    # # fcgr_normalizer = FCGRNormalizer(method='asinh', scale="median_nz",
    # #                                  clip_low=float(1.0), clip_high=float(99.0), c=float(1e4))
    # #
    # # f = CGR.normalize(fcgr)
    # # fcgr_normalizer.fit([f], ks=[k])
    # # V = fcgr_normalizer.transform01(f, k=k, L=length)
    # # img_uint8 = FCGRNormalizer.to_uint8_from_01(V, white_is_high=True)
    # # img = Image.fromarray(img_uint8)
    # # plt.imshow(img, cmap="gray", origin="upper")
    # # plt.show()
    #
    # with open(f".gui_temp_outputs/t3_run/t3_run_bloated1.pkl", 'rb') as f:
    #     pickle_content = pickle.load(f)
    #
    # all_keys = list(pickle_content.keys())[1:]
    #
    # segment_dist = []
    #
    # for key in sorted(all_keys):
    #     segment_dist.append(pickle_content[key]['distance'])
    # print(len(segment_dist))
    #
    # segment_dist = np.asarray(segment_dist)
    # print(len(segment_dist[segment_dist < 0.24]) / len(segment_dist))
    #
    # # print(pickle_content[0]['distance'])

    distances = pd.read_csv("Data/bloated_chr1.csv")["DSSIM_distance"]
    distances = np.asarray(distances)
    print(len(distances[distances < 0.24]) / len(distances))
