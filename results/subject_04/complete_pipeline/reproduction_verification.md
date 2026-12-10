# Standalone development reproduction

This run used the authorized `subject_04_placeholder` video and its paired contact file. The raw video and reference fingerprints and file sizes matched the existing local intake manifest. The prediction receipt was verified before any reference bytes were opened. A separate evaluation process then checked the reference fingerprint and computed contact FFT rates on the frozen window plan.

The stage directories were later renamed to sort as `stage01` through `stage10`. The prediction receipt records the renamed CSV path, and the evaluation receipt records the updated prediction receipt checksum. The saved predictions, evaluation tables, and figures retain their original bytes.

## Execution

These commands reproduce the run in a new output directory using 64-bit Python 3.13 and the pinned dependencies. Supply the authorized video and its paired contact file before running them. [Dataset instructions](../../../datasets/subject_04/VIDEO_PLACEHOLDER.md)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B main.py --video datasets/subject_04/vid.avi --output results/new_run --save-visuals
.\.venv\Scripts\python.exe -B main.py evaluate --predictions results/new_run --reference datasets/subject_04/ground_truth.txt --save-visuals
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Prediction took **507.64 s** including video hashing, decoding, analysis, figure export and sealing. Separate evaluation took **10.88 s** including figure export. The fresh pinned environment passed `pip check`, and all **13** regression tests passed in **38.90 s**.

Windows Media Foundation decoded **2,016** frames at **29.505479 FPS**, **640 × 480**. Nominal duration was **68.326293 s** and the decoder timestamp span was **68.292401 s**. Native frame 0 had **146** connected superpixels with a **45 px** SLIC region size. Counts across the video ranged from **142 to 156**, with a median of **148**. Area was conserved on every frame. Maximum frame RGB conservation error was zero. The eight fixed prototypes used the first **60** frames. [Metadata](../stage01_video_extraction/video_metadata.json) · [Superpixel counts](../stage02_superpixel_segmentation/superpixel_counts.csv) · [Calibration](../stage04_colour_grouping/calibration.json)

## Numerical verification

- Both native clock arrays and all ten window identities matched the sealed archive. The first decoded BGR frame also matched its archived pixel fingerprint.
- Ordered IDs can differ between independent segmentation and stored tracking. The per-frame multisets of region area and RGB were identical for all **2,016** frames and **298,451** region observations. All eight prototypes and all **16,128** temporal group RGB samples matched exactly. The **146** frame-zero memberships matched exactly from identical area/RGB and prototypes. Every exported soft-membership row matched recomputation, with a maximum deviation from a unit row sum of **4.44e-16**.
- The 80 eligible group spectra, normalized group weights, ten combined spectra, selected peaks, and BPM estimates matched the archive exactly. The first comparison attempt found that the archived spectrum file contains spectral masses without a dedicated frequency-grid array. The audit verified the grid from the sealed configuration and completed from the existing results.
- All ten reprocessed reference FFT rates and their support statuses matched the archived targets exactly. Both grids reproduced the archived MAE, RMSE, signed bias and within-5 counts.

[Prediction archive audit](prediction_archive_audit.json) · [Exact peak comparison](archive_prediction_comparison.csv) · [Reference and metric archive audit](../stage10_evaluation/evaluation_archive_audit.json)

| Grid | Predicted / planned | Exact contact matches | Within 5 BPM / planned | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 5/5 | 5/5 | 3/5 | 3.56193 BPM | 4.87942 BPM | −3.39850 BPM |
| Secondary | 5/5 | 5/5 | 3/5 | 4.07929 BPM | 5.03572 BPM | −3.99757 BPM |

The selected figure window is primary [0, 20) s. Its aggregate peak is **1.95 Hz (117.0 BPM)** and its contact rate is **125.81 BPM**. Frame 0 and group 0 were selected from the video-only outputs. The archived pooled development result remains **5.40 BPM** primary MAE on **21** exact reference-supported windows from five recordings, with predictions for **23/23** planned windows. The two grids overlap. Physical synchronization and subject independence remain unverified. [Window-level evaluation](../stage10_evaluation/evaluation_windows.csv) · [Evaluation metrics](../stage10_evaluation/evaluation_metrics.csv)

## Figure and data handling

The **22 PNGs** carry 300 DPI metadata and were visually inspected alongside the rendered SVG for legibility, units, labels, and clipping. The SVG exporter used DejaVu Sans bold after a font-weight fallback. The composite and spatial galleries include authorized participant imagery. The published run contains those figures and compact numerical evidence. The original video, contact file and full dense pipeline caches stay local. [Visual index](visual_index.md) · [Methodology SVG](methodology_flowchart.svg)
