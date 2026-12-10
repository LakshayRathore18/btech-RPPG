# Methodology

## Native spatial observations

The decoder streams uint8 BGR frames in order. The frame clock records Media Foundation timestamps and nominal index/FPS times. Both sequences must pass the regularity and drift checks in `config.py`. A half-open window is scheduled when both clocks reach its end and assign the same frames. The primary starts are 0, 10, 20 seconds and so on. Secondary starts are one second later.

Each frame is converted once to OpenCV uint8 Lab. SLIC runs independently on the full frame with target 150, region size `max(2, round(sqrt(height * width / 150)))`, compactness 10, ten iterations and a 25% connectivity threshold. Remaining disconnected components are assigned distinct 4-connected local labels. The original BGR pixels supply float64 RGB means and integer region areas. Complete area and area-weighted RGB conservation are checked. The mean-colour image is a display of those measurements.

## Fixed colour groups

Fit up to eight prototypes during the first two decoder seconds. For positive-intensity RGB vectors, divide each channel by the channel sum. Deterministic ordering and an area-weighted centroid followed by farthest-point seeds initialize area-weighted Lloyd updates. The fit stops at a displacement of at most `1e-8` when occupied prototypes stabilize, or after 50 iterations. Duplicate and empty prototypes are removed. Calibration frames remain in the prediction timeline.

For each region, evaluate the Gaussian membership over chromaticity distances with sigma 0.025 and normalize the weights across prototypes. Each group’s mean uses original RGB and weights equal to membership times pixel area. The frame and group area thresholds are 99% and 0.5% of the full frame. A minimum of two fitted groups is required to form eligible group observations. Missing groups stay unavailable. The maximum-membership overlay and masks show the group with greatest membership and the heatmaps show the underlying soft weights.

## POS and temporal support

For every valid contiguous RGB run, slide a 1.6-second block one sample at a time. Block length is rounded up to an even number of samples. Divide by per-block channel means. Compute `X = G − B` and `Y = −2R + G + B`. Zero-phase third-order Butterworth SOS filtering limits both projections to 0.7–3.5 Hz. Combine them as `S = X + αY`, where `α = std(X) / std(Y)` uses filtered values. Subtract each block’s mean and sum overlapping valid blocks. Apply a second-order zero-phase filter in the same band to finite runs of at least 45 samples, with 15 samples of odd padding.

The inherited shared POS/CHROM support calculation is retained as a window eligibility mask. Intersect its longest shared interior within the window with the filtered POS interior and keep the longest remaining span. Interior samples must be at least 15 samples from a filter-run end. A contributing group needs full RGB observations in the window and at least 80% interior samples. The emitted waveform and frequency estimates are POS-based.

## FFT, aggregation and BPM

Linearly detrend each retained group signal and compute a one-sided Hann periodogram at its native sample count. Retain bins in 0.7–3.5 Hz and normalize in-band mass. Concentration is the fraction within ±0.10 Hz of a valid dominant native peak. Interpolate each spectrum linearly onto the common 0.01 Hz grid and renormalize it. Group weights are proportional to one plus concentration. Sum the weighted spectra bin by bin.

Two or more groups must contribute and share support for at least 60% of the window’s exposure, measured by native decoder intervals. The strongest combined bin must be an interior local maximum, outside a band-edge guard of half the median native spacing, with no tied dominant bins. A supported peak gives BPM as 60 times its frequency. Other windows carry an explicit abstention reason.

## Contact evaluation

Validate the frozen prediction receipt and use the exact window keys. Rebase the video and contact clocks to their own first timestamps under a declared common-zero assumption. Average finite duplicates, require boundary brackets, and reject supported intervals containing contact gaps over 0.25 s or nonfinite waveform samples. Resample to the inverse median unique contact interval, linearly detrend and apply a symmetric Hann window before FFT. Evaluate the dominant 0.7–3.5 Hz contact peak when the in-band power and peak-dominance checks pass. Keep unavailable references and prediction abstentions in planned counts.
