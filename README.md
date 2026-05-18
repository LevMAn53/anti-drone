# anti-drone

Code, prediction files, per-sequence metric scores, and pinned environments accompanying:

> **A Zero-Shot Comparison of Correlation Filter, Siamese, and Transformer Architectures for Small UAV Tracking on the Anti-UAV Benchmark.** Lev Manylyak, National University of Kyiv-Mohyla Academy (NaUKMA). Submitted to *Наукові записки НаУКМА. Комп'ютерні науки*.

This repository contains everything needed to reproduce the results reported in the manuscript, including the per-sequence metric distributions used for the paired statistical tests in Section 3.

---

## What's in this repository

```
.
├── README.md                          # this file
├── ECO.ipynb                          # ECO eval pipeline (CPU)
├── Nanotrack.ipynb                    # NanoTrack eval pipeline
├── OSTrack.ipynb                      # OSTrack eval pipeline
├── SUTrack.ipynb                      # SUTrack eval pipeline
├── per_sequence_postprocess.py        # recomputes per-sequence metrics + Wilcoxon
├── requirements/
│   ├── eco.txt                        # PyTorch 1.13.1, OpenCV 4.8.1.78
│   ├── nanotrack.txt                  # PyTorch 2.10.0+cu128, OpenCV 4.10.0
│   ├── ostrack.txt                    # PyTorch 2.10.0+cu128, OpenCV 4.13.0.92
│   └── sutrack.txt                    # PyTorch 2.10.0+cu128, OpenCV 4.13.0.92
├── results_raw/
│   ├── ECO/                           # 318 .txt files, one per sequence
│   ├── NanoTrack/                     # 318 .txt files
│   ├── OSTrack/                       # 318 .txt files
│   └── SUTrack/                       # 318 .txt files
└── per_sequence_metrics/
    ├── ECO_per_sequence.csv           # 318 rows: sequence_id, AUC, P@20px, NP
    ├── NanoTrack_per_sequence.csv
    ├── OSTrack_per_sequence.csv
    └── SUTrack_per_sequence.csv
```

Each `.txt` file under `results_raw/{Tracker}/` is one predicted bounding box per row in `x,y,w,h` format, in frame order, for the corresponding RGB sequence of the Anti-UAV benchmark. Frames where the ground truth `exist` flag is 0 hold the placeholder `0,0,0,0` and are excluded from accuracy computation.

Each `_per_sequence.csv` contains one row per (tracker, sequence) pair with the three accuracy metrics computed using the function in `per_sequence_postprocess.py` (identical to the in-notebook implementation).

---

## Headline results

All numbers below are means over 318 sequences (160 train + 67 val + 91 test), evaluated zero-shot with off-the-shelf pretrained weights and no fine-tuning. Higher is better for all metrics.

| Tracker   | Architecture           | AUC ↑  | P@20px ↑ | NP ↑   | Sequences |
|-----------|------------------------|--------|----------|--------|-----------|
| ECO       | Correlation filter     | 0.4547 | 0.5757   | 0.5427 | 318/318   |
| NanoTrack | Siamese                | 0.4074 | 0.5150   | 0.4857 | 318/318   |
| OSTrack   | Transformer (1-stream) | 0.6139 | 0.7565   | 0.7115 | 318/318   |
| SUTrack   | Transformer (1-stream) | 0.7327 | 0.9132   | 0.8521 | 318/318   |

### Paired statistical tests on per-sequence AUC

| Comparison              | Mean diff   | Wilcoxon p   | Bootstrap 95% CI       |
|-------------------------|-------------|--------------|------------------------|
| ECO vs NanoTrack        | +0.0470     | 2.7 × 10⁻⁷   | [+0.027, +0.068]       |
| OSTrack vs NanoTrack    | +0.2077     | 1.3 × 10⁻⁴³  | —                      |

ECO outperformed NanoTrack on 204 of 318 sequences (wins 64.2%, losses 34.9%, ties 0.9%). The close pair is therefore a small but statistically significant ECO advantage, not a tie.

---

## Reproducing the results

### 1. Dataset

Download the Anti-UAV benchmark (Jiang et al., 2021) from its [official repository](https://github.com/ucas-vg/Anti-UAV). The expected directory layout is:

```
anti-drone/
├── train/{sequence_id}/visible.mp4, visible.json
├── val/{sequence_id}/visible.mp4, visible.json
└── test/{sequence_id}/visible.mp4, visible.json
```

Only the RGB (`visible.mp4`) modality is used in this study; the paired infrared stream is out of scope.

### 2. Tracker upstream sources

Each notebook clones the upstream tracker implementation at a pinned commit. To reproduce exactly, check out the same commit before running:

| Tracker   | Upstream repository                                | Commit    |
|-----------|----------------------------------------------------|-----------|
| ECO       | https://github.com/visionml/pytracking             | `7eb9e74` |
| NanoTrack | (uses OpenCV's built-in `TrackerNano` — no clone)  | —         |
| OSTrack   | https://github.com/botaoye/OSTrack                 | `33b5e12` |
| SUTrack   | https://github.com/chenxin-dlut/SUTrack            | `d65052d` |

NanoTrack uses the official NanoTrackV2 ONNX weights `nanotrack_backbone_sim.onnx` and `nanotrack_head_sim.onnx` from [HonglinChu/SiamTrackers](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack/models/nanotrackv2). The notebook downloads these at runtime.

### 3. Environment

Each tracker uses a different pinned environment because ECO's legacy operations are incompatible with the newer PyTorch / CUDA build used by the other three:

```bash
# ECO (CPU runtime in Colab)
pip install -r requirements/eco.txt

# NanoTrack, OSTrack, SUTrack (GPU runtime in Colab, NVIDIA T4)
pip install -r requirements/nanotrack.txt   # or ostrack.txt / sutrack.txt
```

Python 3.10 throughout. All four trackers operate in a single deterministic forward pass per frame; we verified that two independent runs on a representative sequence produce identical per-frame predictions.

### 4. Run the four eval notebooks

Each notebook expects to find the Anti-UAV dataset at the path set in its first cells, and writes its raw predictions to `results_raw/{Tracker}/{split}_{seq}_visible.txt`. Open each notebook in Google Colab (or any Jupyter environment matching the pinned versions above) and run all cells.

### 5. Recompute per-sequence metrics

After running the four eval notebooks (or directly from the predictions already in `results_raw/`), run:

```bash
python per_sequence_postprocess.py
```

This re-reads the `.txt` files in `results_raw/`, recomputes per-sequence AUC / P@20px / NP using the same metric function as the eval notebooks, writes the four `per_sequence_metrics/*.csv` files, and prints the paired Wilcoxon test result for ECO vs NanoTrack along with a 95% bootstrap CI. The script requires only `scipy` beyond the standard library.

Set `PROJECT_ROOT` near the top of the script to point to this repo's root (the default assumes Google Drive at `/content/drive/MyDrive/anti-drone`).

---

## Evaluation protocol (summary)

Trackers were initialized at the first frame where the ground-truth `exist` flag is 1, using the ground-truth bounding box as the initial target state. Trackers were not re-initialized after occlusion or target absence. Accuracy metrics were computed only over visible frames. Across the 5.7% of frames where the target is marked absent, trackers continued running and returned predicted boxes; those frames are excluded from accuracy computation.

The three accuracy metrics are computed exactly as in the manuscript Section 2.4 and the `metrics_for_sequence()` function in `per_sequence_postprocess.py`:

- **Success AUC** — area under the success plot, IoU thresholds 0–1 in 0.05 steps, strict `>` comparison.
- **P@20px** — proportion of visible frames where the center-to-center distance is ≤ 20 pixels.
- **Normalized Precision (NP)** — AUC of the normalized-precision curve, with the center error divided by the ground-truth box diagonal, thresholds 0–0.5 in 0.01 steps.

---

## License

Code in this repository is released under the MIT License. The Anti-UAV benchmark and the four upstream tracker implementations retain their original licenses; please consult them before redistribution.

## Contact

Lev Manylyak — `levmanulak@gmail.com` — National University of Kyiv-Mohyla Academy (NaUKMA), Kyiv, Ukraine.
