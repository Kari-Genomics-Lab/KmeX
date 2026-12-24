<p align="center">
  <img src="assets/kmex_logo.png" alt="KmeX logo" width="220">
</p>

# KmeX

KmeX is a desktop application for exploring, comparing and generating DNA sequences through their
k-mer composition, using **Frequency Chaos Game Representation (FCGR)**. You load FASTA files,
and KmeX shows their k-mer frequencies as FCGR images, compares sequences or regions with several
distance measures, finds representative segments of a genome, and builds synthetic sequences with a
chosen k-mer profile.

---

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Features](#features)
  - [FCGR Analysis](#1-fcgr-analysis)
  - [FCGR Comparison](#2-fcgr-comparison)
  - [Comparison w. Representative](#3-comparison-w-representative)
  - [Synthetic sequence generator](#synthetic-sequence-generator)
- [Distance measures](#distance-measures)
- [Dataset](#dataset)
- [Building standalone apps](#building-standalone-apps)
- [Project structure](#project-structure)

---

## Installation

### Option A: download a prebuilt app

Prebuilt apps for **macOS**, **Windows** and **Linux** are attached to each
[GitHub Release](https://github.com/Niousha12/KmeX/releases). Download the archive for your system,
unzip it, and run **KmeX**. You do not need Python.

| System | Download | Run                                                                   |
|---|---|-----------------------------------------------------------------------|
| macOS (Apple Silicon) | `KmeX-macOS.zip` | Unzip and open **KmeX.app** (you can move it to *Applications* first) |
| Windows | `KmeX-Windows.zip` | Unzip and run **KmeX/KmeX.exe**                                       |
| Linux | `KmeX-Linux.tar.gz` | `tar -xzf KmeX-Linux.tar.gz && ./KmeX/KmeX`                           |

The first launch can take 10–30 seconds while Matplotlib builds its font cache. Later launches are faster.

#### First launch on macOS: "KmeX Not Opened"

KmeX is not signed with an Apple Developer ID, so macOS blocks it the first time with the message
*"Apple could not verify 'KmeX' is free of malware…"*. Allow it once, using either method:

- **System Settings:** click **Done** on the pop-up, open **System Settings → Privacy & Security**,
  scroll down to *"KmeX" was blocked…*, click **Open Anyway**, and confirm with your password.
- **Terminal:** remove the download quarantine flag, then open the app normally:
  ```bash
  xattr -dr com.apple.quarantine /path/to/KmeX.app
  ```

If macOS says the app *"is damaged and can't be opened"*, use the Terminal command above.

#### First launch on Windows: "Windows protected your PC"

The app is not code-signed, so Microsoft Defender SmartScreen may show a warning. Click
**More info → Run anyway**.

#### Linux

To add KmeX to your application menu, edit the paths in `KmeX/KmeX.desktop` to where you extracted
it, then copy the file to `~/.local/share/applications/`.

### Option B: run from source

Requires Python 3.10 or newer (the CI builds use 3.11).

```bash
git clone https://github.com/Niousha12/KmeX.git
cd KmeX
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python kmex.py
```

On Linux you may also need Tk: `sudo apt-get install python3-tk`.

---

## Quick start

1. Start KmeX and open the **FCGR Analysis** tab.
2. Click **Upload** and choose one or more FASTA files (`.fa`, `.fasta`, `.fna`, `.ffn`, `.faa`, `.frn`).
3. Pick a file from the list, choose **k**, and optionally a **Start**/**End** range.
4. Click **Run Analysis**.

Every file you upload is also offered in the sequence pickers of the other tabs.

---

## Features

The window has three tabs in the top navigation bar, plus a light/dark theme switch. Every plot can
be saved as PNG, and tables can be exported as CSV.

### 1. FCGR Analysis

Look at the k-mer composition of a single sequence.

- **Sequence list:** upload, select and remove FASTA files. Choose any sub-range with Start/End.
- **3-mer panel:** 3-mer frequency histogram of the selected region.
- **k-mer panel (k = 2–9):**
  - the FCGR image, with hover tooltips that show the k-mer and its count under the cursor;
  - a k-mer frequency table, with **Download Full Table** to export every k-mer count as CSV.
- **Generator:** opens the [synthetic sequence generator](#synthetic-sequence-generator).
- **Download:** saves the selected region as a FASTA file.

### 2. FCGR Comparison

Compare two sequences, or two regions of the same sequence, side by side.

- Choose **Sequence 1** and **Sequence 2** and a region of each, with sliders or Start/End fields.
- **Segment size:** *Variable* lets you set each region freely. *Fix* locks both regions to the same length.
- Per-sequence transforms: **Reverse Complement** and **Shuffle** (apply the transformation on the selected sequence).
- Pick **k** and a **distance measure**, then click **Plot**. KmeX shows the FCGR of each region,
  their **difference image**, and the distance between them.

### 3. Comparison w. Representative

Compare every segment of a *source* sequence against one **representative segment** taken from a
*representative* sequence. The two can be the same genome or different ones.

- **Source Sequence:** the sequence that is cut into consecutive, non-overlapping segments.
- **Representative from:** the sequence the representative segment comes from.
- **Segment size:** the length of each segment, in bp.
- **Representative selection:**
  - **RepSeg** (exact): computes the FCGR of every segment of the representative sequence, builds the full pairwise
    distance matrix, and takes the centroid (lowest mean distance) as the representative segment.
  - **aRepSeg** (approximate, faster): randomly samples *N* candidate segments, drops outliers with the
    IQR rule and resamples until *N* are kept, then takes the centroid of the sample.
  - Both methods skip segments that contain `N` or have compression ratio < 0.04.
  - You can also turn the algorithm off and set the representative's Start/End yourself.
- **Outputs:**
  - **distance plot** of every source segment to the representative, as a *Bar*, *Line* or *Histogram* plot
    (export as CSV, or save the plot as PNG);
  - **3D MDS** of all segments and the representative, from the pairwise distance matrix;
  - **FCGR viewer** that steps through the segments, showing the representative, the selected segment and their difference;
  - **statistics panel** with a Spearman correlation scatter of k-mer frequencies (representative vs. selected segment);
  - **Download representative segment** as FASTA.

### Synthetic sequence generator

Opened with **Generator** in the FCGR Analysis tab. You design a k-mer profile and KmeX builds a DNA
sequence that matches it.

- **2-mers / 3-mers tabs:** set the target frequency of each k-mer with sliders. Each slider shows the
  *Input* value, the *Calibrated* value and the *Output* value.
- **k-mers tab:** set selected k-mers for larger k (up to 6) and see a summary of the generation result.
- Set the **sequence length**. KmeX shows the length after generation and the minimum length needed
  for a 1% error (ε = 1%).
- **Generate**, then **Save Sequence**. The new sequence is added to the uploaded list under a name you
  choose, so you can analyze and compare it like any other file.

How it works (`sequence_generation/`): k-mer probabilities are turned into integer k-mer counts, a
de Bruijn graph is built from the counts and balanced so that an Eulerian path exists, and the
sequence is read from that path.

---

## Dataset

KmeX works with any FASTA file you upload, so the folder below is optional. The analysis scripts
and paper figures expect this layout:

```
Data/
├── Human/chromosomes/      chr1.fna, chr2.fna, ...
├── Lungfish/chromosomes/
└── <Other species>/chromosomes/
```


The datasets used in the paper are available on [Zenodo](https://doi.org/10.5281/zenodo.25583226).

[//]: # (---)

[//]: # ()
[//]: # (## Building standalone apps)

[//]: # ()
[//]: # (PyInstaller cannot cross-compile, so each app must be built on its own OS:)

[//]: # ()
[//]: # (```bash)

[//]: # (pip install -r requirements.txt)

[//]: # (pyinstaller --noconfirm kmex.spec)

[//]: # (```)

[//]: # ()
[//]: # (The result is `dist/KmeX.app` on macOS and `dist/KmeX/` on Windows and Linux. The `Data/` folder is)

[//]: # (not bundled.)

[//]: # ()
[//]: # (The GitHub Actions workflow &#40;`.github/workflows/build.yml`&#41; builds all three platforms. Run it from)

[//]: # (the Actions tab to get the build files, or push a tag such as `v1.0.0` to publish them on a GitHub)

[//]: # (Release. App icons are generated from `assets/kmex_logo.png` by `packaging/make_icons.py`.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## Project structure)

[//]: # ()
[//]: # (| Path | Role |)

[//]: # (|---|---|)

[//]: # (| `kmex.py` | GUI application &#40;entry point&#41; |)

[//]: # (| `chaos_game_representation.py` | `CGR` class: FCGR computation and normalization |)

[//]: # (| `representative_selection.py` | Representative &#40;centroid&#41; segment selection and outlier detection |)

[//]: # (| `distances/distance_metrics.py` | Distance measures |)

[//]: # (| `compress_dna.py` | DNA compressor used to filter low-complexity segments |)

[//]: # (| `sequence_generation/` | Synthetic sequence generation &#40;sampling, reconstruction, de Bruijn graph&#41; |)

[//]: # (| `chromosomes_holder.py`, `constants.py` | Genome loading and global settings for the analysis scripts |)

[//]: # (| `Extra_analysis/` | Research scripts used for the paper |)

[//]: # (| `kmex.spec`, `packaging/`, `assets/` | Packaging configuration, icons and GUI images |)
