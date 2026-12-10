# Contactless Heart Rate Estimation Using Colour-Grouped Superpixels

Estimate heart rate from native video frames using full-frame colour regions and their temporal pulse spectra. The pipeline runs offline on Windows and produces one optional estimate per complete analysis window. Contact waveform evaluation is a separate command.

**New to rPPG? Start with [PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md).** The selected recording achieved **3.56 BPM primary MAE** across five matched windows. The **5.40 BPM archived development MAE** pools 21 matched primary windows from five recordings.

## Complete pipeline

![Complete pipeline from native video frame to comparison with contact heart rate](results/subject_04/complete_pipeline/complete_pipeline_visual.png)

[Full visual index](results/subject_04/complete_pipeline/visual_index.md) · [Methodology flowchart](results/subject_04/complete_pipeline/methodology_flowchart.svg) · [Reproduction verification](results/subject_04/complete_pipeline/reproduction_verification.md)

## Install

Use **64-bit Python 3.13 on Windows** with Windows Media Foundation available. Install the pinned dependencies in a fresh environment from this directory.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The verified environment uses OpenCV contrib 5.1.0.95 for SLIC and Media Foundation decoding, NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2. SLIC and the signal pipeline run on the CPU. Full video execution is supported on Windows through Media Foundation. Linux and macOS lack this decoder and were outside verification.

## Input

Place authorized inputs under `datasets/subject_04/` to follow the commands below. The upload contains the figures and compact results. Supply the original video and paired contact reference locally to reproduce the selected run. [Dataset layout](datasets/subject_04/README.md) · [Recording metadata and dataset access](datasets/subject_04/VIDEO_PLACEHOLDER.md)

For other authorized inputs, use a fixed-resolution video with frame count and FPS metadata, finite, regularly spaced Media Foundation timestamps and at least one complete 20-second window. The synthetic regression fixture uses constant-rate MJPG AVI. Evaluation uses the waveform and timestamps from the paired contact file.

## Run

Run both commands in Windows PowerShell from this directory.

```powershell
.\.venv\Scripts\python.exe main.py --video datasets/subject_04/vid.avi --output results/new_run --save-visuals
.\.venv\Scripts\python.exe main.py evaluate --predictions results/new_run --reference datasets/subject_04/ground_truth.txt --save-visuals
```

Without `--output`, prediction creates a timestamped directory under `results/`. Evaluation defaults to a new `stage10_evaluation/` directory within the prediction run. Existing destinations cause an error. Drop `--save-visuals` to generate the tables, numerical arrays and receipts only. Both commands print progress as they run.

The first test command runs all engineering checks. The second runs the synthetic video demonstration.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_cli.py -v
```

The demonstration generates a synthetic video and a separate contact signal in a temporary directory, then executes a copy of the standalone source from that directory.

## Selected development demonstration

The `subject_04` demonstration decoded **2,016 frames** at **29.505479 FPS** and **640 × 480**. The nominal clip duration was **68.33 seconds**. Frame 0 had **146 connected superpixels**, and the first 60 frames yielded eight calibrated colour prototypes. Evaluation used the paired contact FFT after predictions were sealed.

| Scope | Grid | Predicted / planned | Exact reference matches | Within 5 BPM / planned | MAE | RMSE | Bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected raw-video demonstration | Primary | 5/5 | 5/5 | 3/5 | 3.56 BPM | 4.88 BPM | −3.40 BPM |
| Selected raw-video demonstration | Secondary | 5/5 | 5/5 | 3/5 | 4.08 BPM | 5.04 BPM | −4.00 BPM |
| Pooled archived development evaluation across five recordings | Primary | 23/23 | 21/23 | 15/23 | 5.40 BPM | 10.96 BPM | −3.15 BPM |

The selected run reproduced all ten archived window estimates and the contact FFT targets. Its primary MAE describes this one selected recording. The pooled row summarises archived targets and predictions from five development recordings. Both grids overlap, and physical synchronization and independent-subject validation remain open.

The saved evaluation includes the BPM and signed error for every window. [Window-level comparison](results/subject_04/stage10_evaluation/evaluation_windows.csv) · [Evaluation metrics](results/subject_04/stage10_evaluation/evaluation_metrics.csv)

## Results by stage

| Result subdirectory | Included outputs |
| --- | --- |
| [1. Video extraction](results/subject_04/stage1_video_extraction/) | Native decoder metadata, frame times and sampled frames. |
| [2. Superpixel segmentation](results/subject_04/stage2_superpixel_segmentation/) | SLIC counts by frame, label-map figure and boundary overlay. |
| [3. RGB extraction](results/subject_04/stage3_rgb_extraction/) | Mean-colour reconstruction, area histogram and frame-zero RGB and area. |
| [4. Colour grouping](results/subject_04/stage4_colour_grouping/) | Prototype swatches, membership overlay, individual group masks, soft heatmaps and frame-zero memberships. |
| [5. Temporal signals](results/subject_04/stage5_temporal_signals/) | Group and individual RGB traces, availability and a one-second CSV excerpt. |
| [6. POS signal extraction](results/subject_04/stage6_pos_signal_extraction/) | Filtered group signals, POS block, alpha excerpt and filter response. |
| [7. Frequency analysis](results/subject_04/stage7_frequency_analysis/) | Group FFTs, eligibility, power and dominant bins. |
| [8. Spectral aggregation](results/subject_04/stage8_spectral_aggregation/) | Spectral weighting and combination figure, group weights by window. |
| [9. Heart rate estimation](results/subject_04/stage9_heart_rate_estimation/) | Peak and BPM timeline, frozen predictions and coverage. |
| [10. Evaluation](results/subject_04/stage10_evaluation/) | Predicted and reference BPM, errors, coverage, metrics and evaluation receipt. |
| [Complete pipeline](results/subject_04/complete_pipeline/) | Composite, methodology SVG, window plan, provenance, prediction receipt and verification. |

### Representative stage figures

| Stage | Demonstration |
| --- | --- |
| 1. Original video frame | ![Original frame at native resolution](results/subject_04/stage1_video_extraction/original_frame.png) |
| 2. SLIC superpixels | ![SLIC boundaries over frame zero](results/subject_04/stage2_superpixel_segmentation/boundary_overlay.png) |
| 3. Mean superpixel colour | ![Frame reconstructed from the mean RGB of each superpixel](results/subject_04/stage3_rgb_extraction/mean_superpixel_colours.png) |
| 4. Eight colour groups | ![Individual maximum-membership masks for all eight colour groups](results/subject_04/stage4_colour_grouping/max_membership_masks.png) |
| 5. Temporal RGB | ![Temporal red, green and blue signals across the eight groups](results/subject_04/stage5_temporal_signals/all_group_rgb.png) |
| 6. POS pulse | ![Filtered POS pulse signals and alpha traces](results/subject_04/stage6_pos_signal_extraction/pulses_and_alpha.png) |
| 7. FFT spectra | ![Native FFT spectra for eligible groups](results/subject_04/stage7_frequency_analysis/frequency_spectra.png) |
| 8. Weighted aggregation | ![Group weights and the combined frequency spectrum](results/subject_04/stage8_spectral_aggregation/spectral_aggregation.png) |
| 9. Final BPM | ![Selected peak and estimated BPM across windows](results/subject_04/stage9_heart_rate_estimation/heart_rate.png) |
| 10. Predicted versus reference BPM | ![Predicted and contact-reference BPM, errors and coverage](results/subject_04/stage10_evaluation/evaluation.png) |

The primary grid uses 20-second half-open windows with 10-second starts at 0, 10, 20 seconds and so on. The secondary grid has a one-second offset. Use `--primary-only` when reproducing a primary-only schedule. Tables retain window bounds, frame IDs and abstentions. Visuals reuse a representative native frame and the first planned analysis window, while the BPM timeline includes every planned window.

Evaluation verifies the prediction receipt before reading the contact file. It reports MAE, RMSE and signed bias (estimate minus reference) on exactly matched windows where both values are available. Coverage and within-5 BPM counts retain the planned denominator, with a separate within-5 fraction among jointly supported windows. Metrics are reported for each grid.

Read [Methodology](docs/METHODOLOGY.md), [Reproducibility](docs/REPRODUCIBILITY.md) and [Limitations](docs/LIMITATIONS.md) for the numerical path and interpretation. Coherent colour changes can be mistaken for pulse. The development recordings have unverified physical synchronization and subject independence, and overlapping windows give correlated errors. The method lacks independent clinical validation.
