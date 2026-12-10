# Reproducibility

The numerical source is the archived projection-filtered, bounded colour-group predictor at commit `c8cb0cd4192656fc1bab0793a26eeb59d28f7b71`, retained by the final research freeze at `bbd632e9367675010de3f11830932d2e9f049ab7`. Native video extraction uses the archived independent SLIC adapter. Prediction parameters are frozen in `config.py`. Each run stores input content SHA-256, native metadata, dependency versions, the configuration and its digest, the exact window plan, and a receipt covering the completed prediction CSV and its provenance. Evaluation records the prediction receipt and contact file checksums.

## Environment

64-bit Python 3.13.13 on Windows, OpenCV contrib 5.1.0.95, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. The OpenCV video reader requests Windows Media Foundation explicitly. SLIC is a CPU operation, configured with 12 OpenCV threads. No CUDA build is required. The engineering verification used one OpenBLAS/OpenMP thread.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## File conventions

CSV frame, window, region and group indices start at zero. Start and end times are in seconds, and sample slices are half-open. `last_frame` is inclusive. Missing RGB or signal samples remain NaN in numerical arrays. Unavailable BPM and errors are blank in the CSVs. The stage 7 numerical archive stores native frequency in Hz, power density and normalized mass as three rows per eligible group. Stage 8 stores the common frequency grid and the weighted group and aggregate spectra as named arrays. Stage 6 stores time, summed overlap-added samples, filtered waveforms, support counts, sample status, filter-edge distance, and the inherited admission mask.

## Engineering verification

A new virtual environment installed all four pinned dependencies and passed pip check. All 13 standalone tests passed. The suite exercises SLIC and RGB conservation, deterministic grouping, POS, filtering, FFTs, aggregation, peak selection, invalid inputs, missing support and isolated reference evaluation. Its synthetic CLI test copies the source to a temporary directory, decodes a 25 FPS MJPG AVI through Windows Media Foundation, and reports 90.0 BPM for the generated 1.5 Hz signal on each grid. It verifies stage files, overwrite rejection and prediction-receipt validation before reference access. The rendered pipeline, evaluation, soft membership, POS and spectral aggregation figures were inspected. The separate coherent-nuisance fixture preserves the false estimate of 67.8 BPM.

The cache replay verified 25 derived input files against archived SHA-256 seals. Ten generated frames matched the source SLIC labels, RGB means and pixel areas exactly. On five development recordings, replay from archived superpixel RGB and area matched the eight calibration prototypes and sampled soft memberships exactly. Available stored group RGB was identical. The POS sample counts, status and support masks matched the source calculations. Overlap-added and filtered pulse values agreed to 1e-13 absolute tolerance, including the separately stored final POS traces where available.

All 43 planned windows reproduced the archived window keys and selected rates. The comparison used the original spectral tolerances (1e-12 absolute and 1e-10 relative) and rate tolerance (1e-8). The 343 eligible group spectral masses and all 43 aggregate spectral masses had zero observed numerical difference. Group eligibility, interior bounds and weights matched. The archived schedule used only the primary grid for one of the five recordings. Use the primary-only mode to reproduce that schedule.

| Grid | Predicted / planned | Exact reference matches | Within 5 BPM / planned | MAE (BPM) | RMSE (BPM) | Signed bias (BPM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 23 / 23 | 21 | 15 / 23 | 5.40194 | 10.96477 | −3.15245 |
| Secondary | 20 / 20 | 18 | 11 / 20 | 6.86377 | 12.50947 | −2.66258 |

The table recomputes errors from the reproduced predictions and archived contact FFT targets. Synthetic contact tests compare the reference FFT and support rules with the source implementation. The archive replay starts with derived spatial measurements and archived reference targets. The five-recording cache replay covers derived inputs. The selected raw-video verification below also covers original video and contact inputs for one recording. The window grids overlap, and development alignment and subject independence remain unverified.

## Selected raw-video reproduction

The standalone Windows run processed the entire authorized development video, produced and sealed predictions, and evaluated the paired raw contact file in a separate command. It matched archived native clocks, RGB and area observations, group traces, estimates, and contact targets. Primary MAE was 3.56193 BPM across five supported windows. This verifies one raw-video reproduction in addition to the earlier cache-based checks. The published run includes the authorized figures and compact outputs. The raw video and physiological reference are local inputs. [Engineering report](../results/subject_04/complete_pipeline/reproduction_verification.md) · [Visual index](../results/subject_04/complete_pipeline/visual_index.md)
