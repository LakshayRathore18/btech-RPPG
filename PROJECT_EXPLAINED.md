# How this project estimates heart rate from video

You can follow this guide with basic Python. All small calculations marked **Example** use made-up numbers. The **Demonstration results** section uses saved measurements from the selected development recording.

The saved demonstration figures, code and configuration are included in this project. To run prediction on a recording, supply an authorized video. To evaluate the predictions, also supply its paired contact waveform. [Input layout](datasets/subject_04/VIDEO_PLACEHOLDER.md)

## 1. From a heartbeat to a camera measurement

**Heart rate** is how often the heart beats. **BPM** means beats per minute. If the heart beats once every second, that is 60 BPM. For most adults, the commonly taught resting range is around 60–100 BPM. Resting rates vary with the person and circumstances. A value measured during a recording does not by itself establish a person's resting rate.

**Photoplethysmography (PPG)** uses light to measure changes associated with blood volume. A contact PPG sensor, such as a finger sensor, shines light into tissue and measures the light that passes through or reflects back. Each pulse changes the amount of blood in the tissue a little. Blood absorbs light differently across colour channels, so the amount of light reaching the sensor also changes a little.

**Remote photoplethysmography (rPPG)** looks for these changes from a distance. A standard colour camera repeatedly measures red, green and blue light. A pulse can leave a small repeating pattern in those measurements. Each change is subtle, and motion, shadows and camera noise can make larger changes. Averaging many pixels and checking how colours change over many frames can reveal patterns that are hard to see by eye.

The project tries to estimate a heart rate from the whole frame. This tests whether small colour regions can supply enough evidence without a face detector, face crop or persistent tracking of individual regions. Full-frame processing also admits the background, clothes and anything else visible. The pipeline uses classical image and signal processing. Colour calibration is an unsupervised clustering step, which means it fits groups from unlabelled colours in this video. The project uses no trained heart-rate model or neural network.

## 2. The complete pipeline

```text
Video → frames → SLIC superpixels → average RGB and pixel area
      → up to eight colour groups → RGB histories over time
      → POS candidate pulse traces → FFT power spectra
      → weighted average of spectra → strongest valid peak → BPM
                                                               ↓
Paired contact waveform ───────────────────────→ exact-window evaluation
```

Individual frames tell us **where** colours are. The RGB histories tell us **how** those colours change over time. The spectra show **how fast** the changes repeat. The video-only path stops at sealed predictions. The optional contact step measures how well those predictions agree with the reference.

[Methodology figure](results/subject_04/complete_pipeline/methodology_flowchart.svg) · [Stage figure index](results/subject_04/complete_pipeline/visual_index.md)

### Running the standalone folder

Start in this folder on Windows with 64-bit Python 3.13 and the dependencies in [requirements.txt](requirements.txt). The reader uses Windows Media Foundation. See the [README](README.md) for environment setup. These are example paths for authorized local inputs and a fresh output folder.

```powershell
.\.venv\Scripts\python.exe main.py --video datasets/subject_04/vid.avi --output results/new_run --save-visuals
.\.venv\Scripts\python.exe main.py evaluate --predictions results/new_run --reference datasets/subject_04/ground_truth.txt --save-visuals
```

The first command only needs the video. The second uses the completed run and its paired reference. You can point either command at an input stored elsewhere. Existing output folders are rejected. The optional `--save-visuals` flag creates pictures for inspection and the tables and arrays are written either way. Use `--primary-only` on the prediction command if only the primary window schedule is needed. [Command entry point](main.py) · [Input layout](datasets/subject_04/VIDEO_PLACEHOLDER.md)

## 3. Stage 1 · Read the video in order

**Input.** A video file. A **frame** is one image in the video. A **pixel** is one spot in that image with three colour readings. **Resolution** tells us how many pixels are across and down. **Frames per second (FPS)** tells us how many images are sampled in one second. A **timestamp** tells us when a frame occurs on the video clock.

The code uses OpenCV, a library for computer vision, to **decode** the video into images using Windows Media Foundation. It checks that the reader uses that backend, that it reads exactly the frame count declared by the file, and that the dimensions stay fixed. Each frame must have three 8-bit channels with integer values from 0 to 255. OpenCV supplies them in blue, green, red order, called BGR.

For each frame the code records its position in the sequence, the decoder time and the nominal time `index / FPS`. Decoder times must be finite, nonnegative and strictly increasing. The planner later checks the frame interval and accumulated clock difference before treating the samples as regularly spaced. FPS must exceed twice the highest frequency the filters are set to use. This is the **Nyquist limit**, the rule that the fastest cycle we want to represent needs more than two samples per cycle. Consecutive frames let us see small changes at the same sampling rate across the recording.

**Example.** At 25 FPS, frames 0 through 3 have nominal times 0, 0.04, 0.08 and 0.12 seconds. Sampling only one of those frames would tell us its colour but nothing about how the colour is changing.

**Output.** Native frames feed stages 2 and 3 as they are decoded. The saved timestamp table feeds window planning. In the demonstration, the video was **640 × 480**, **2,016 frames** at **29.505479 FPS**. Frame count divided by FPS gives **68.326293 s** of nominal duration. The first-to-last decoder timestamp span was **68.292401 s**. The duration counts one frame interval per frame, while the span measures the time between the first and last sample.

[Implementation](pipeline/stage01_video_extraction.py) · [Run metadata](results/subject_04/stage01_video_extraction/video_metadata.json) · [Figure showing sampled frames](results/subject_04/stage01_video_extraction/sample_frames.png)

## 4. Stage 2 · Split each frame into SLIC superpixels

**Input.** One full video frame. A **superpixel** is a small connected patch of pixels. Working with patches reduces hundreds of thousands of individual readings to roughly 150 region measurements per frame. It also gives us an opportunity to average small pixel-level fluctuations within each patch.

**SLIC** stands for **Simple Linear Iterative Clustering**. **Clustering** means grouping items by similarity. First OpenCV converts BGR to **Lab**, a colour representation with one lightness coordinate (`L`) and two colour coordinates (`a` and `b`, roughly green–red and blue–yellow). SLIC uses both Lab colour and pixel position. It starts with centres spread across the image. Nearby pixels compete for centres using colour difference and distance on the image. The centre of each patch is updated from its assigned pixels, and the assignment and update repeat. **Compactness** controls the balance between neatly shaped patches and following colour boundaries. Larger values give spatial closeness more influence. An **iteration** is one round of assigning and updating.

The project asks for a target of 150 and uses the approximate side length `max(2, round(sqrt(width × height / 150)))`. At 640 × 480 that is 45 pixels. A few hundred patches would create more work and smaller averages, while very few patches could mix distinct surfaces. The standalone files establish 150 as the configured scale for this trade-off. They give no measured optimum for that target.

OpenCV uses compactness **10**, **10 iterations** and a **25% minimum-element connectivity setting** to clean up small components relative to the expected patch size. The code then splits any remaining disconnected pieces with the same label. **Four-connected** means you can walk from pixel to pixel by moving up, down, left or right within a patch. Pixels that only touch at corners are disconnected by this rule. Labels are numbered again from zero. The rounded spacing, actual frame boundaries and connectivity rules make 150 approximate. Frame 0 produced **146** regions. The range was **142–156**, with a median of **148**. SLIC starts fresh each frame, so changes in colour, motion or lighting can move the borders and change the labels. The saved label 12 in one frame is just a local number.

**Example.** A tiny frame could be split like this. The letters mark connected regions. Three separated positions that happen to have the same shade may still belong to different regions.

```text
A A A B B
A A B B B
C C C B B
```

**Output.** A label at every pixel tells stage 3 which original pixels to average. The run also saves region counts and the side-length setting.

[Implementation](pipeline/stage02_superpixel_segmentation.py) · [SLIC figure](results/subject_04/stage02_superpixel_segmentation/segmentation.png) · [Counts by frame](results/subject_04/stage02_superpixel_segmentation/superpixel_counts.csv)

## 5. Stage 3 · Measure the original RGB of each superpixel

**Input.** The original BGR frame and the same frame's SLIC labels. The code counts the pixels in each label and sums each colour channel within that label. It divides each sum by that region's count and reports the means in red, green, blue order (**RGB**). A region's **pixel area** is simply its pixel count. Saving it lets later stages give large regions more influence when they represent more of the image.

**Example.** A three-pixel region with original RGB readings `(90, 60, 30)`, `(120, 90, 60)` and `(150, 120, 90)` has area 3. Its red mean is `(90 + 120 + 150) / 3 = 120`. Green averages to 90 and blue to 60. The stored observation is `RGB = (120, 90, 60)`.

A mean-colour picture paints each patch with its measured mean so we can see what the averaging kept. The measurement always comes from the original pixels. The code checks that the labels account for all pixels and that an area-weighted average of the region means reproduces the direct frame average to within `1e-10` per channel. The maximum observed difference in the demonstration was zero.

**Output.** About 150 rows of `(R, G, B, pixel area)` per frame. Frame 0 supplied 146 rows. The full demonstration supplied **298,451** region observations. Stage 4 uses their colour and area.

[Implementation](pipeline/stage03_rgb_extraction.py) · [Mean-colour figure](results/subject_04/stage03_rgb_extraction/mean_superpixel_colours.png) · [Area histogram](results/subject_04/stage03_rgb_extraction/area_distribution.png)

## 6. Stage 4 · Put patches into fixed colour groups

**Input.** Region RGB and area from each frame, with decoder times. A SLIC superpixel is one small connected image patch. A **colour group** collects contributions from patches with similar colour proportions. A patch on one side of the image and a disconnected patch on the other side may contribute to the same group. Each group can represent any visible material, including background or skin.

### Separate colour proportions from overall intensity

**Chromaticity** is the proportion of the total RGB reading that comes from each channel. The code calculates `q = (R, G, B) / (R + G + B)`. **Example.** Both `(120, 90, 30)` and `(60, 45, 15)` produce `(0.50, 0.375, 0.125)`. The second triplet is half as bright in this example, but the proportions stay the same. This helps with brightness changes that scale all channels together. Coloured lighting or camera adjustments can still change the proportions. Rows whose three channels sum to zero cannot be divided by that sum. They are excluded from fitting and pooling.

### Fit the prototypes once, from the first two seconds

A **prototype**, also called a **centre**, is a representative chromaticity. The fit uses the frames from the first decoder timestamp up to, excluding, that timestamp plus two seconds. This gave **60 frames** and **eight prototypes** in the demonstration. The calibration frames also remain in the prediction timeline.

1. Sort the input rows and then the chromaticity rows in a fixed order, by the three channels and area. The fixed ordering makes equal choices repeatable.
2. Start the first centre at the area-weighted mean chromaticity. A patch with twice the area counts twice as much in this mean.
3. To seed another centre, pick the chromaticity whose closest existing centre is farthest away. Repeat until there are eight centres or all rows are already represented at zero distance.
4. Perform **area-weighted Lloyd clustering**. Lloyd's method alternates two operations. Assign each calibration row to its nearest centre in chromaticity space, then move each centre to the area-weighted mean of its assigned rows. The code uses squared Euclidean distance, the sum of the squared channel differences.
5. Remove duplicate centres and centres without assigned examples. Stop when the occupied centres move at most `1e-8` with no duplicates removed in that round, or after 50 updates. A final occupancy check can remove any remaining empty centres. The implementation can return fewer than eight.

Assigning a row to exactly one centre during fitting is **hard assignment**. The centres then stay fixed. This gives each group a consistent colour meaning throughout the recording, even when the individual patches that represent it change. Eight groups compress roughly 150 local readings into a small set of colour histories while allowing different colours to have separate signals. The standalone records verify that eight were used and reproduced. They provide no standalone group-count sensitivity table that establishes why eight beats other counts, so eight is described here as the chosen setting.

### Give each region a share in several groups

For prediction the code uses **soft assignment**, meaning each region can give a fraction of its contribution to several groups. If `d²(i,g)` is the squared distance between patch `i` and group `g`, the unnormalized membership is `exp(−(d²(i,g) − min_g d²(i,g)) / (2 × sigma²))`. Divide by the sum across groups for that patch. Subtracting its smallest squared distance before exponentiating keeps the arithmetic stable and preserves the final ratios.

`sigma = 0.025` controls how quickly the score falls with distance. A smaller sigma makes membership concentrate on the nearest centre. A larger sigma spreads more of it to other centres. Because membership changes gradually around a boundary, a small colour change can gently transfer weight instead of switching a patch all at once.

For each group, the **weight in pixel units** is `patch area × membership`. The group area is the sum of those weights. The group RGB is the weighted average of the patch RGB values from stage 3.

**Example.** These illustrative memberships already sum to one per patch. The real code computes them from the prototype distances.

| Patch | Original RGB mean | Pixel area | A membership | B membership | A weight | B weight |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | (120, 90, 60) | 100 | 0.8 | 0.2 | 80 | 20 |
| 2 | (100, 80, 60) | 50 | 0.6 | 0.4 | 30 | 20 |
| 3 | (60, 80, 100) | 100 | 0.1 | 0.9 | 10 | 90 |
| 4 | (80, 100, 120) | 50 | 0.2 | 0.8 | 10 | 40 |

- A gets 130 pixel units. Its red total is `80×120 + 30×100 + 10×60 + 10×80 = 14,000`. Its green and blue totals are 11,400 and 8,800. Divide each by 130 to get **(107.69, 87.69, 67.69)**.
- B gets 170 pixel units. Its weighted RGB totals are 13,000, 14,600 and 16,200. Divide each by 170 to get **(76.47, 85.88, 95.29)**.
- The two group areas sum to 300, the original pixel count in the example. Patch 1 contributes to both groups.

A maximum-membership overlay displays each region with the single colour of its most likely group. In the example it would show patch 1 entirely as A. In the actual pooled measurements, 20 of its 100 weighted pixel units still go to B. The soft heatmaps display the fractions.

**Output.** The group prototypes, memberships and per-frame pooled RGB and areas. Stage 5 arranges these measurements over time.

[Implementation](pipeline/stage04_colour_grouping.py) · [Prototype swatches](results/subject_04/stage04_colour_grouping/prototype_swatches.png) · [Maximum-membership display](results/subject_04/stage04_colour_grouping/max_membership_overlay.png) · [Soft heatmaps](results/subject_04/stage04_colour_grouping/soft_membership_heatmaps.png)

## 7. Stage 5 · Build red, green and blue histories

**Input.** The fixed prototypes and each frame's region RGB and area. The code calls the stage 4 pooling function for each frame, then stores the outputs with axes for frame, group and colour. A **time series** is one ordered list of readings over time. For eight groups there are eight red, eight green and eight blue series, or **24 individual RGB channels**. Each group also has an area history.

**Example.** Four consecutive frames for one group, at roughly the demonstration FPS:

| Time (s) | Red | Green | Blue |
| ---: | ---: | ---: | ---: |
| 0.000 | 107.7 | 87.7 | 67.7 |
| 0.034 | 107.8 | 87.9 | 67.8 |
| 0.068 | 107.8 | 88.0 | 67.8 |
| 0.102 | 107.7 | 87.8 | 67.7 |

Read down the green column to get the green history. These values show what a small change looks like. Four samples alone cannot establish a repeating pulse.

The frame needs measured regions covering at least **99%** of its pixel area and at least **two** fitted groups. This area check counts measured regions before zero-sum colours are excluded. A particular group's sum of `area × membership` must reach **0.5%** of full-frame area. At 640 × 480 that is 1,536 weighted pixel units. An unsupported group's RGB stays **NaN**, a numerical marker for a missing value. A **validity mask** is a list of yes/no flags, one per group and frame, that says whether all three values are finite. This keeps missing observations visible to later stages. The table also records excluded zero-sum pixels and an effective region count, `(sum of weights)² / sum of squared weights`, which is larger when weight is spread over many similarly influential patches.

**Output.** The RGB arrays and support measurements. Stage 6 takes one group's three RGB columns at a time.

[Implementation](pipeline/stage05_temporal_signals.py) · [Group RGB figure](results/subject_04/stage05_temporal_signals/all_group_rgb.png) · [Area and availability figure](results/subject_04/stage05_temporal_signals/group_area_and_availability.png)

## 8. Stage 6 · Turn each group's RGB into a POS pulse trace

**Input.** One group's red, green and blue histories and the video FPS. **POS** means **Plane-Orthogonal-to-Skin**. The name describes making two new colour-change measurements in a plane perpendicular to a shared colour direction. Here that direction is equal relative change in all three normalized channels. A group's RGB can change because of blood, motion, changing light or camera adjustments. POS helps suppress changes that affect normalized channels together.

### Normalize and project within short blocks

The code works on consecutive, finite, in-range RGB runs. A **run** is a stretch with no missing samples. Values must be from 0 to 255. The code takes a block of about **1.6 s**, advances one frame, and takes the next block. It rounds the frame count up to the next even integer, keeping it if already even. This is **48 samples** at the demonstration FPS. A short local block gives each channel a nearby baseline as overall lighting or colour changes. A separate, much longer window will later estimate the rate.

In each block, calculate the mean of each channel over time and divide every reading by its own channel mean. All three means must exceed `1e-8`. This **normalization** expresses each reading relative to its own channel baseline. **Example.** If the mean red is 100, a red reading of 102 becomes 1.02, or 2% above its local mean.

Using the normalized series, calculate two projections, or new signals made by mixing the three channels:

```text
X = G − B
Y = G + B − 2R
```

The numbers describe two directions of colour change. X measures the difference between green and blue. Y compares their sum with twice red. Both sets of coefficients sum to zero. If all normalized channels move up by the same amount, that amount cancels in both projections. A change that affects the channels differently can remain. Motion and coloured lighting can still create such changes.

### Bandpass filter the projections

**Frequency** is how many times a pattern repeats each second. The unit is **hertz (Hz)**, or cycles per second. **Noise** here means unwanted variation, such as rapid camera fluctuations or slow drift in brightness. Some unwanted variation can also look periodic. A **filter** changes how much different frequencies contribute. A **bandpass** keeps frequencies within a selected range comparatively strong and attenuates those outside it.

The projections use a **third-order Butterworth bandpass** set to **0.7–3.5 Hz**, or **42–210 BPM** after multiplication by 60. This range focuses the estimate on a broad pulse-rate search band. A Butterworth filter has a smooth response with a flat passband near its centre. The **order** controls the complexity and steepness of the transition, with higher order generally making the transition sharper for the same design. Third-order is the design argument passed to SciPy. The bandpass transformation and the two filtering passes affect the resulting response. The code uses **second-order sections**, a way to implement the filter as a series of small calculations for numerical stability.

The filter runs forward and backward using `sosfiltfilt`. This produces **zero-phase** filtering, meaning the operation avoids the usual one-direction time shift. It needs future samples, so this project processes the saved recording offline. **Odd padding** extends a block by a reflection about the end value to reduce abrupt edges. The projection padding length is computed from the filter sections, and a block must be longer than that padding. Filtering before measuring the spread keeps slow drift and fast noise from setting the balance between the two projections.

### Balance, centre and join the blocks

**Standard deviation** measures how much a set of readings typically varies around its average. For each block the code computes the standard deviations of the filtered X and Y and uses their ratio:

```text
alpha = std(filtered X) / std(filtered Y)
S = filtered X + alpha × filtered Y
```

**Example.** If the filtered X has a spread of 0.012 and the filtered Y a spread of 0.006, alpha is 2. At a sample where filtered X is 0.006 and filtered Y is 0.004, `S = 0.006 + 2 × 0.004 = 0.014`. Alpha puts the two spreads on a similar scale. The code requires both spreads to be finite and greater than `1e-10`. It subtracts the mean of S to centre the block around zero and discards a nonfinite or nearly flat result.

**Overlap-add** means adding each centred block into its original sample positions. If two blocks contribute 0.02 and 0.01 at the same sample, the sum is 0.03. The code saves the contributing block count separately. A location with no blocks remains missing. The summed trace receives a **second-order** zero-phase Butterworth bandpass in the same band, on each finite run with at least **45 samples** and **15 samples of odd padding**. This limits out-of-band changes introduced as the overlapping contributions vary and gives stage 7 one continuous candidate pulse trace where the data support it.

### Record usable signal support

Filter ends can behave differently from the middle. The code records each filtered sample's distance from the nearer run end. It also computes a shared admission mask using two auxiliary support calculations on the same RGB runs:

- The first uses unfiltered POS projections, one-frame steps, centred blocks and straight overlap-add.
- The second uses the colour mixes `3R − 2G` and `1.5R + G − 1.5B`, filters them, and subtracts the scaled second mix from the first. It uses half-block steps and a symmetric Hann taper, which smoothly reduces the ends of each block to zero before overlap-add.
- Each auxiliary sum goes through the same final filtering and edge-distance calculation. The shared mask is true only where both have support at least 15 samples from the ends of their filtered runs. Stage 7 also checks the emitted POS trace's own edge distance.

These auxiliary calculations determine where an FFT may be taken. The FFT uses the candidate POS trace defined by the filtered X and Y above.

**Output.** Up to **eight candidate pulse signals**, one per group, with sample counts, status, edge distances and admission flags. Three RGB channels go into POS for each group and one pulse trace comes out. The trace contains possible pulse information and can still contain periodic interference.

[Implementation](pipeline/stage06_pos_signal_extraction.py) · [POS block figure](results/subject_04/stage06_pos_signal_extraction/pos_block.png) · [Pulse and alpha figure](results/subject_04/stage06_pos_signal_extraction/pulses_and_alpha.png) · [Butterworth response](results/subject_04/stage06_pos_signal_extraction/butterworth_response.png)

## 9. Stage 7 · Find repeating patterns with the FFT

**Input.** The candidate pulse traces, support masks, RGB validity and the two video clocks. A **time-domain signal** gives one measurement at each time, like the height of a wave every time you look. A **frequency-domain spectrum** shows the different rates of repetition in the wave and how much power is associated with each rate. One trace can contain multiple frequencies because pulse, motion, lighting and imperfect filtering can all contribute at once.

**FFT** means **Fast Fourier Transform**. It is an efficient way to measure how strongly sampled data match waves of different frequencies. POS gives us a waveform with likely pulse content. The FFT helps tell which repeating patterns have the strongest evidence. A **frequency bin** is one tested frequency. **Power** describes the strength of the corresponding component, based on its squared magnitude. A **dominant frequency** is the one with the strongest power in the range of interest.

**Example.** A spectrum with the following made-up values has its strongest power at **1.2 Hz**. At **2.0 Hz** the repetition is faster, and the power is lower.

| Frequency | Power |
| ---: | ---: |
| 0.8 Hz | 2 |
| 1.2 Hz | 8 |
| 2.0 Hz | 3 |

### Plan the windows and find supported samples

A **window** is an interval over which the code estimates one rate. It is **half-open**, so `[0, 20)` includes 0 seconds and excludes samples at 20 seconds. **Window length** is 20 seconds so the analysis can see many cycles and distinguish closer frequencies than it could in a short block. **Stride** is 10 seconds, the difference between consecutive start times. The primary schedule starts at 0, 10, 20 seconds and continues if the video is long enough. The secondary schedule starts at 1, 11, 21 seconds and so on. It measures sensitivity to a one-second schedule shift. Adjacent windows on each grid share about half their duration. The two grids also overlap each other.

The clock checks allow a maximum per-interval error of 2% of a nominal frame period and a difference of up to a quarter frame between decoder and nominal time. The nominal timestamps must agree with `index / FPS` within `1e-9 s`. A window needs both clocks to reach its end, the same frame membership on both clocks, and at least 8 expected samples. Excluded tail intervals are logged separately from planned windows.

Within a planned window, find the group's longest uninterrupted stretch allowed by the shared support mask. Within that stretch, keep the longest stretch of emitted POS samples at least 15 samples from a filtered-run end. A group contributes only if every RGB observation in the original window is present and the retained stretch covers at least **80%** of expected window samples, rounded up. For example, out of 590 expected samples it needs at least 472 interior samples. Groups that fail are recorded with a reason.

### Build one spectrum per eligible group

1. **Detrend** the retained signal by fitting and removing a straight line. This takes away its mean and slow upward or downward tilt.
2. Apply a **Hann window**, a smooth taper that downweights samples near the two ends. Abruptly cutting a wave can spread power into nearby frequencies, called **spectral leakage**. The taper reduces this effect. SciPy applies the Hann taper inside its periodogram.
3. Compute a **one-sided periodogram**, an FFT-based estimate of power per hertz over the nonnegative frequencies. Use the original number of retained samples as the FFT length, without adding extra samples. Reject a nonfinite or nearly flat detrended signal or a nonfinite spectrum.
4. Keep bins from 0.7 to 3.5 Hz. Require at least three in-band bins and band power above both an absolute floor and a fraction of total power. **Band power** is the sum of the in-band power densities times their bin spacing. Normalize by dividing the band-bin powers by their sum. The resulting **spectral mass** has a total of 1, so each number is the fraction of the group's in-band evidence at that bin.
5. Find a valid native dominant peak for the concentration calculation in stage 8. Then put the whole band spectrum on the same **common frequency grid** for all groups. **Linear interpolation** estimates a value between two bins by drawing a straight line between them. Assign zero outside the available native band-bin range. Divide again by the sum of the interpolated values, so the common-grid mass also sums to 1.

The **native bin spacing** is `FPS / retained sample count`. A full 20-second signal has about 0.05 Hz spacing, or about 3 BPM. Trimming to a shorter support stretch makes the spacing wider. The common grid samples the interpolated spectrum every **0.01 Hz** (0.6 BPM) at 281 points. Interpolation helps match coordinates across groups. It adds no measurements and leaves the native resolving ability governed by the actual data length and taper.

**Output.** Up to **eight power spectra per window**, with many frequencies in each spectrum. The saved results include native power density and mass, eligible interior bounds and peak diagnostics. Stage 8 uses the normalized common-grid spectra.

[Implementation](pipeline/stage07_frequency_analysis.py) · [FFT figure](results/subject_04/stage07_frequency_analysis/frequency_spectra.png)

## 10. Stage 8 · Combine the group spectra bin by bin

**Input.** Eligible common-grid spectra, the group concentrations and the groups' supported time spans. Some group traces have a clear repeating pattern. Others have their power spread out over several different rates. **Spectral concentration** measures how tightly a group's in-band mass sits around its valid dominant native peak. Add the native mass at frequencies within **±0.10 Hz** of that peak. If the dominant native peak is invalid, the concentration is zero. The code clips the result to the range 0–1.

Each group gets `raw weight = 1 + concentration`, which lies between 1 and 2. Every eligible spectrum retains a baseline vote. Concentration gives limited extra influence to sharply focused spectra because a clear repeating pattern can be useful, and it can also come from motion or lighting. The final group weight is its raw weight divided by the sum of all raw weights. The final weights sum to 1.

**Example.** Suppose two eligible groups already have common-grid mass as shown. For this simplified example suppose their native concentrations equal the masses at their dominant bins, with the other bins outside the ±0.10 Hz radius. A has concentration 0.60 and B has 0.40. Raw weights are 1.60 and 1.40. Dividing by 3.00 gives about **0.5333** and **0.4667**.

| Frequency | Group A mass | Group B mass | Combined mass calculation |
| ---: | ---: | ---: | --- |
| 0.8 Hz | 0.10 | 0.20 | `0.5333×0.10 + 0.4667×0.20 ≈ 0.1467` |
| 1.2 Hz | 0.60 | 0.40 | `0.5333×0.60 + 0.4667×0.40 ≈ 0.5067` |
| 1.6 Hz | 0.20 | 0.30 | `0.5333×0.20 + 0.4667×0.30 ≈ 0.2467` |
| 2.0 Hz | 0.10 | 0.10 | `0.5333×0.10 + 0.4667×0.10 = 0.1000` |

Think of several graphs laid over one another. At each frequency on the horizontal axis, average the heights with the group weights. Keeping the whole spectrum preserves competing and shared evidence for each frequency. The group peak frequencies themselves are never averaged.

At least **two eligible groups** are needed. The code counts how many eligible group interiors cover each frame. It adds the time from each frame timestamp to the next, clipped to the window, only where at least two eligible interiors overlap. There must be some shared coverage, and it must reach **60%** of the full target duration, or 12 seconds in a 20-second window. This avoids basing a rate on one patch family or on evidence separated too far in time. Groups can still share the same interference.

**Output.** A combined spectrum, normalized weights, shared coverage and a validity reason when applicable. Stage 9 checks the strongest bin. A spectrum can be saved for inspection even if its coverage is too low for a BPM estimate.

[Implementation](pipeline/stage08_spectral_aggregation.py) · [Aggregation figure](results/subject_04/stage08_spectral_aggregation/spectral_aggregation.png)

## 11. Stage 9 · Turn the strongest valid peak into BPM

**Input.** The aggregate spectrum and its support checks. The code finds the largest power in the combined spectrum. A **local maximum** is a peak higher than nearby values. The chosen bin must be an interior local peak and strictly outside the guarded strip at either band edge. The strip width is **half the median native bin spacing** across eligible groups. It helps reject dominant power near the point where the analysis band was cut. A tie within relative tolerance `1e-12` also invalidates the estimate. If the global maximum fails, the window has a missing BPM and a reason. The code does not fall back to the next peak.

The peak finder also saves up to three strong local candidates at least **0.10 Hz** apart. A **harmonic** is a frequency related to another by a whole-number multiple. The code flags a strong local peak near half or twice the winning frequency, using a **20% of winning power** threshold and a frequency tolerance of the largest of 0.10 Hz, twice the edge guard and the bin spacing. The flag is a diagnostic and leaves an otherwise valid rate in place.

**Example.** `1.2 Hz × 60 = 72 BPM` and `2.0 Hz × 60 = 120 BPM`. Multiply by 60 because a minute contains 60 seconds. The winner is chosen by power among the checks above. One frame supplies colour readings, while a full time window supplies the repetitions needed to estimate a rate.

**Output.** One optional BPM per planned window. The prediction row includes its time bounds, first and last frame indices, centre time, count of eligible groups, coverage, peak and any reason for an **abstention**, which is a deliberate missing estimate. The completed run saves the prediction table, window plan and input/configuration provenance. A receipt seals those three files using SHA-256 checksums, digital fingerprints that detect changes on rereading. Stage 10 uses the sealed window plan and predictions.

[Implementation](pipeline/stage09_heart_rate_estimation.py) · [Receipt code](utils/file_handling.py) · [Peak and BPM timeline](results/subject_04/stage09_heart_rate_estimation/heart_rate.png)

## 12. Stage 10 · Compare predictions with contact PPG

**Input.** The sealed video predictions and a separate text file with three equally long rows of space-separated numbers. The rows contain contact PPG waveform samples, device-reported heart rates and timestamps in seconds. **Ground truth** here means the reference estimate derived from the paired contact PPG waveform. The middle row is parsed for the file layout. Reference BPM is computed from the waveform and timestamps.

### Match the same time windows

Predictions are sealed before any reference bytes are read. This keeps the test values from influencing colour calibration, the window choices or the rates. The evaluator first verifies the receipt and exact window identities, including grid, window index, start and end times, and the first and last frame IDs. It checks the frozen inputs again after evaluating. For each sealed window, evaluate the contact waveform over the matching time interval.

Each clock is rebased to its own first timestamp. For example, if the contact clock first reads 100.0 s, the reading at 101.0 s is treated as 1.0 s into that recording. The video window bounds are likewise expressed relative to the first decoder timestamp. **Synchronization** means that the clocks point to the same physical moments. Rebasing assumes a common start and provides exact agreement between the declared window coordinates. The physical start offset was unverified, and the code fits no shift from observed errors. If the heart rate changes, an offset could put different rates in two windows with the same written start and end.

### Calculate the contact rate from the waveform

1. Read the contact timestamps in time order. Repeated timestamps are combined by averaging their waveform values when they are all finite. A bad value in a duplicate set keeps that time unavailable. The median interval between unique timestamps must be 0.01–0.10 s.
2. Check that the contact waveform covers the window and brackets its boundaries. Reject a nonfinite waveform value in that support or any gap larger than 0.25 s. A bracket means a sample at or before the start and one at or after the end.
3. **Resample** onto evenly spaced times starting at the exact window start, keeping times strictly before the end. The new sampling frequency is one divided by the median unique contact interval. Estimate values between existing points by linear interpolation.
4. Remove the best-fitting straight-line trend, taper with a symmetric Hann window, and use a real FFT to measure squared magnitudes at nonnegative frequencies. Look in the same 0.7–3.5 Hz band. A flat signal, zero band power, or less than 10% of total spectral power in the band fails the reference check.
5. Find contact peaks, permitting band endpoints as candidates when their power is locally highest. Keep up to two peaks separated by at least two native bins, subject to a tiny tolerance. If the runner-up has at least 75% of the stronger peak's power, the reference is marked unavailable as ambiguous. Otherwise the strongest supported peak times 60 gives contact BPM.

### Measure the errors and keep the denominators visible

When both BPM values exist, define **signed error** as `predicted BPM − reference BPM`. Its absolute value is the error size in BPM. A negative signed value means the prediction was lower. Report the following separately for each grid.

| Measure | Meaning |
| --- | --- |
| MAE, mean absolute error | Average absolute error. This is the primary metric because it directly answers how many BPM the estimate missed by on average among matched windows. |
| MSE, mean squared error | Average of the squared signed errors, in BPM². Squaring emphasizes larger misses. This is an intermediate calculation for RMSE. |
| RMSE, root mean squared error | Square root of MSE, in BPM. Larger misses influence it more than they influence MAE. |
| Signed bias | Average signed error. Positive and negative errors can cancel. |
| Prediction coverage | Number of planned windows with a prediction divided by all planned windows. Reference coverage uses available references over the same denominator. |
| Within 5 BPM | Count windows with both values and absolute error at most 5 BPM. Report that count over all planned windows and also over jointly supported windows. |

**Example.** Predictions of 72 and 84 BPM against references of 70 and 90 give signed errors +2 and −6. MAE is `(2 + 6) / 2 = 4 BPM`. MSE is `(2² + 6²) / 2 = 20 BPM²`, so RMSE is `sqrt(20) ≈ 4.47 BPM`. Bias is `(2 − 6) / 2 = −2 BPM`. One of the two pairs is within 5 BPM. If a third planned window had no prediction, MAE would still use the two pairs, coverage would be 2/3 and the within-5 result would be 1/3 planned and 1/2 jointly supported.

**Output.** An evaluation row for every planned window, metrics by grid and an evaluation receipt with input and result checksums. Missing predictions or references stay in the planned counts. Error averages use only the pairs for which an error can be calculated.

[Implementation](pipeline/stage10_evaluation.py) · [Evaluation figure](results/subject_04/stage10_evaluation/evaluation.png) · [Saved window comparisons](results/subject_04/stage10_evaluation/evaluation_windows.csv)

## 13. Actual demonstration results

These values are from the saved `subject_04` run on the selected development recording. Values below are rounded for reading. The metric calculations use the unrounded CSV values. In the first window, the combined peak was **1.95 Hz**, giving **117 BPM**, and the contact target was **125.805002… BPM**. It missed by **8.805002… BPM** on the low side.

| Primary window | Predicted BPM | Reference BPM | Signed error (BPM) | Absolute error (BPM) | Within 5 BPM |
| --- | ---: | ---: | ---: | ---: | --- |
| 0–20 s | 117 | 125.81 | −8.81 | 8.81 | No |
| 10–30 s | 132 | 131.80 | +0.20 | 0.20 | Yes |
| 20–40 s | 126 | 131.80 | −5.80 | 5.80 | No |
| 30–50 s | 132 | 131.80 | +0.20 | 0.20 | Yes |
| 40–60 s | 126 | 128.80 | −2.80 | 2.80 | Yes |

The sum of the five absolute errors is about **17.80965 BPM**, giving **3.56193 BPM MAE**. MSE is about **23.80877 BPM²**, giving **4.87942 BPM RMSE**. The sum of signed errors is about **−16.99251 BPM**, giving **−3.39850 BPM bias**. There were **5/5 predictions**, **5/5 supported references** and **3/5** within 5 BPM.

| Scope | Predicted / planned | Exact joint support | Within 5 BPM / planned | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected recording, primary | 5/5 | 5/5 | 3/5 | **3.56 BPM** | **4.88 BPM** | **−3.40 BPM** |
| Selected recording, secondary | 5/5 | 5/5 | 3/5 | 4.08 BPM | 5.04 BPM | −4.00 BPM |
| Five development recordings, pooled primary | 23/23 | 21/23 | 15/23 | **5.40 BPM** | 10.96 BPM | −3.15 BPM |

The selected primary result describes five overlapping windows from one recording. The secondary grid shifts the starts by one second and reuses much of the same video. The pooled result uses **21 reference-supported, exactly matched windows across five development recordings**. There were **23 planned windows**, all with predictions, and two lacked supported references. The pooled value is a window-level average, so recordings with more matched windows contribute more errors. The standalone reproducibility notes report the pooled result from replayed derived data and saved contact targets. The raw-video demonstration exercised the full input-to-evaluation route for the selected recording. Neither set of results establishes independent-subject performance. Physical synchronization remains unverified.

The saved engineering report records 13 standalone tests passing. The isolated synthetic video test recovered a 1.5 Hz signal as 90 BPM on both grids. A separate synthetic test produced a plausible 67.8 BPM estimate from periodic interference with no pulse, showing why a valid spectral peak alone cannot confirm the source.

[Exact window data](results/subject_04/stage10_evaluation/evaluation_windows.csv) · [Saved metrics](results/subject_04/stage10_evaluation/evaluation_metrics.csv) · [Full-pipeline composite with participant imagery](results/subject_04/complete_pipeline/complete_pipeline_visual.png) · [Run verification](results/subject_04/complete_pipeline/reproduction_verification.md) · [Standalone pooled results and tests](docs/REPRODUCIBILITY.md)

## 14. What the project contributes and where it can fail

- **Full-frame spatial measurements.** The project turns the image into connected patches and reduces each patch to the colours and area measured from its original pixels.
- **A consistent colour history across changing patches.** Fixed prototypes and soft, area-weighted pooling carry a group's colour meaning through time, even though the SLIC labels and patch shapes change.
- **A video-only estimate with explicit support checks.** The POS, spectral weighting and peak checks join evidence across eligible groups. The outputs retain the spectra, eligibility and abstention reasons so they can be inspected.
- **Separate reference evaluation.** Saved window keys and receipts make it possible to audit which predictions and contact measurements were compared.

**Motion and lighting.** Motion can change the amount and type of skin, background or fabric in a region. Shadows, changes in exposure and lights with a repeating pattern can alter RGB. A coherent nuisance, meaning an unwanted repeating pattern shared by several groups, can survive the filters and receive strong support in the combined spectrum.

**Background.** The full frame includes objects that can match a prototype and contribute area. Some groups can be mostly background, and two eligible groups may be affected by the same object or lighting change. Small group areas, missing values, irregular times or flat signals can also prevent estimates.

**Time and evaluation.** The filters need future data and the estimate describes a 20-second window. Adjacent windows and the two schedules share video and contact samples, so their errors can be related. Physical clock alignment is unverified. The selected demonstration and the five-recording development summary have limited scope. Subject independence, clinical accuracy and faithful recovery of the physiological waveform have yet to be established.

[Standalone limitations](docs/LIMITATIONS.md)

## 15. Parameter reference

These values are from [config.py](config.py) and the linked stage code. Time values are in seconds unless stated otherwise. A tolerance is a small allowance for rounding in numerical calculations.

### Video, spatial regions and colour

| Parameter | Value | What it controls and why it matters |
| --- | --- | --- |
| `DECODER`, `OPENCV_THREADS` | MSMF, 12 | Selects the Windows Media Foundation backend and OpenCV thread setting. The native clock belongs to this decoder. |
| `MAX_PERIOD_ERROR`, `MAX_DRIFT_FRAMES` | 0.02, 0.25 frames | Maximum interval error as a fraction of a frame period and maximum clock offset in frame periods. Spectral timing depends on regular samples. |
| Nominal timestamp check, FPS minimum | Absolute tolerance `1e-9 s`, FPS strictly greater than 7 | Confirms index/FPS timing and keeps the upper filter frequency below half the sample rate. |
| `SLIC_TARGET` | 150 | Approximate region count through the square-root side-length calculation. This balances measurements and spatial detail. |
| `SLIC_COMPACTNESS`, `SLIC_ITERATIONS` | 10.0, 10 | Balances spatial closeness against colour similarity and sets the number of assignment-update rounds. |
| `SLIC_MIN_ELEMENT_PERCENT` | 25% | OpenCV's connectivity cleanup threshold relative to expected patch size. A final four-connected split gives each disconnected component its own label. |
| `RGB_ATOL` | `1e-10` | Maximum allowed per-channel error in the reconstructed frame RGB mean. |
| `CALIBRATION_SECONDS`, `CENTRE_COUNT` | 2.0, 8 | Length of the video-only colour fit and maximum number of prototypes. |
| `FIT_ITERATIONS`, `FIT_TOLERANCE` | 50, `1e-8` | Maximum Lloyd updates and centre movement threshold for early stopping. |
| `SIGMA` | 0.025 | Controls how quickly soft membership decreases in chromaticity space. |
| `MIN_FRAME_AREA`, `MIN_GROUP_AREA` | 0.99, 0.005 | Fractions of full-frame area required for recorded regions and an individual colour group's weighted contribution. |
| `MIN_GROUPS` | 2 | Minimum number of fitted groups for pooling and eligible groups for aggregation. Also used for concurrent time support. |

### POS, scheduling and spectra

| Parameter | Value | What it controls and why it matters |
| --- | --- | --- |
| `POS_SECONDS`, POS block step | 1.6, one frame | Even sample count obtained by rounding up. Short adaptation with dense overlap. |
| Shared-mask block steps | One frame and half a block | Auxiliary support calculations use straight overlap-add and symmetric Hann taper, respectively. |
| `BAND_HZ` | 0.7–3.5 Hz | Shared signal filter and spectral search band, corresponding to 42–210 BPM. |
| `PROJECTION_ORDER`, `FINAL_ORDER` | 3, 2 | Butterworth design orders for the projections and summed trace. |
| `INTENSITY_FLOOR`, `PROJECTION_FLOOR` | `1e-8`, `1e-10` | Lower bounds for channel means and projection/pulse spreads. They guard against unstable division and flat blocks. |
| `FILTER_PAD_TYPE`, projection padding | Odd, `3 × (2 × SOS count + 1 − matched zero count)` | End extension for forward/backward filtering. The subtracted count is the smaller count of zero trailing numerator or denominator coefficients across sections. A projection block must be longer than the padding. |
| `FINAL_PADDING`, `FINAL_MIN_SAMPLES` | 15, 45 samples | Odd padding and minimum finite-run length for final filtering. |
| `EDGE_TRIM`, `EDGE_DIAGNOSTIC` | 15, 30 samples | The first excludes samples too near a filter end from admission. The second is declared in the configuration and has no effect on the standalone predictor. |
| `WINDOW_SECONDS`, `STRIDE_SECONDS`, `GRID_ANCHORS` | 20, 10, primary 0 and secondary 1 | Window duration, spacing and starting offsets. |
| `MIN_WINDOW_SAMPLES`, `MIN_SPECTRAL_SAMPLES`, `MIN_BAND_BINS` | 8, 4, 3 | Minimum expected frames, retained FFT samples and in-band bins, respectively. |
| `MIN_INTERIOR` | 0.80 | Minimum fraction of expected frames in a group's contiguous supported interior. Requires complete window RGB as well. |
| `STD_FLOOR` | `1e-12` | Rejects nearly flat detrended signals before FFT. |
| `BAND_POWER_FLOOR`, `BAND_FRACTION_FLOOR` | `1e-24`, `1e-8` | In-band integrated power must exceed both the absolute floor and this fraction of overall integrated power. |
| Periodogram settings | Linear detrend, Hann, one-sided, density, FFT length = retained samples | Removes a straight-line trend, tapers ends, shows nonnegative frequencies and keeps native bin spacing. |
| `GRID_STEP_HZ`, `GRID` | 0.01 Hz, 281 points from 0.70 to 3.50 Hz inclusive | Coordinates for averaging spectra. The code constructs the grid with `linspace`; the step constant records the corresponding increment. |
| `PEAK_RADIUS_HZ`, `WEIGHT_BASE` | 0.10 Hz, 1.0 | Neighbourhood used for concentration and baseline raw weight, bounding weights to 1–2 before normalization. |
| `MIN_COVERAGE` | 0.60 | Minimum decoder-time fraction shared by at least two eligible groups. |
| `TOLERANCE`, `PEAK_TIE_RTOL` | `1e-12`, `1e-12` | Small arithmetic allowances for support and frequency comparisons, and relative tolerance for a tied maximum with zero absolute tolerance. |
| `PEAK_SEPARATION_HZ`, candidate count | 0.10 Hz, up to 3 | Separation of reported local top candidates. |
| `HARMONIC_POWER_FRACTION` | 0.20 | Minimum relative local-peak power to flag a peak near half or twice the winner. |
| Aggregate edge guard, `BPM_PER_HZ` | Half of median native bin spacing, 60 | Keeps the dominant bin away from the band edge and converts frequency to BPM. |

### Contact reference and reporting

| Parameter | Value | What it controls and why it matters |
| --- | --- | --- |
| `REFERENCE_CADENCE` | 0.01–0.10 s | Allowed median interval between unique contact sample times. Sets uniform resampling rate. |
| `REFERENCE_MAX_GAP` | 0.25 s | Largest acceptable hole in contact support around the window. |
| Contact spectrum settings | Linear detrend, symmetric Hann, real FFT, squared magnitude | Creates the contact spectrum on uniform samples within the exact window. |
| `REFERENCE_MIN_BAND_FRACTION` | 0.10 | Minimum share of contact spectral power in the pulse band. |
| `REFERENCE_PEAK_SEPARATION_BINS`, `REFERENCE_PEAK_TOLERANCE` | 2 bins, `1e-10 Hz` | Minimum spacing of distinct contact candidates, with rounding allowance. |
| `REFERENCE_COMPETING_POWER` | 0.75 | A second separated peak at or above 75% of the winner's power makes reference BPM unavailable. |
| `WITHIN_BPM` | 5.0 BPM inclusive | Absolute-error threshold used in the planned and jointly supported counts. |

## 16. Professor viva questions

| Question | Short answer |
| --- | --- |
| 1. What is the input and output of the project? | A video goes in. One optional BPM per complete analysis window comes out. Paired contact PPG is an optional evaluation input. |
| 2. What is the difference between heart rate and BPM? | Heart rate is how often the heart beats. BPM is the unit that expresses it per minute. |
| 3. What is PPG? | It measures light changes associated with blood volume. |
| 4. What makes PPG remote here? | A camera measures reflected light from a distance. |
| 5. Why is the pulse hard to see in a video? | The pulse colour change is small and motion or light changes can be much larger. |
| 6. Why process the whole frame? | The project tests whether full-frame colour evidence can support rate estimates without first locating a face. |
| 7. Is this machine learning? | There is unsupervised colour clustering on the current clip. Heart-rate extraction uses classical signal processing without a trained prediction model. |
| 8. Why use the decoder's native FPS? | The conversion from samples to seconds sets both the filter frequencies and the FFT frequency scale. |
| 9. Why keep two video clocks? | Decoder and nominal clocks must agree on the frames in each scheduled window and satisfy the regularity checks. |
| 10. What is a SLIC superpixel? | A connected patch grouped from nearby pixels of similar Lab colour. |
| 11. Why use SLIC? | It reduces the number of measurements while keeping local colour and image boundaries in the grouping. |
| 12. Why target 150 regions? | It is the configured patch scale, balancing spatial detail, averaging and work per frame. An optimum was not established. |
| 13. Why were there 146 patches in frame 0? | The integer spacing, image borders and connectivity operations make the requested count approximate. |
| 14. What does compactness control? | How strongly spatial closeness competes with colour similarity. |
| 15. Why use Lab for SLIC? | It separates a lightness coordinate from two colour coordinates for comparing pixels. |
| 16. Why can region IDs change between frames? | SLIC starts again on every frame and each image receives fresh local labels. |
| 17. Why measure RGB on the original frame? | It preserves the original three colour readings as the input to temporal analysis. Lab was used for segmentation. |
| 18. What is RGB conservation? | Averaging the region RGB values with pixel-area weights reproduces the direct frame RGB mean within tolerance. |
| 19. How does a colour group differ from a superpixel? | A superpixel is a connected patch. A group can pool colour evidence from several disconnected patches. |
| 20. Why divide by R + G + B? | It keeps relative colour proportions the same when all three channels scale equally. |
| 21. Why eight groups? | It is the fixed small set used by the verified implementation. The standalone evidence does not rank other counts. |
| 22. What happens during the first two seconds? | Positive-intensity region colours and areas fit the group's chromaticity centres. |
| 23. Why do centres stay fixed? | Each time series keeps the same colour definition as patches and memberships change. |
| 24. What is Lloyd clustering? | Assign examples to nearby centres, then update the centres to their assigned means. Repeat. |
| 25. Why soft assignment after calibration? | A patch that fits several prototypes can contribute to each in proportion to its membership. |
| 26. What does sigma change? | A smaller sigma concentrates membership on the closest centres. A larger value spreads it. |
| 27. Why weight by area? | A larger patch represents more pixels, so it contributes more at the same membership. |
| 28. Is the coloured overlay the actual group input? | The overlay shows the highest membership for illustration. The pooling uses all memberships and the original RGB means. |
| 29. Why are there 24 temporal RGB channels? | Each of eight groups has three colour histories. |
| 30. What happens to missing observations? | They stay marked unavailable, break POS runs and can exclude a group from a window. |
| 31. Why use POS? | It combines relative RGB changes into a pulse candidate and reduces changes shared equally by the normalized channels. |
| 32. Why use short blocks in POS? | Each block uses local channel means as its baseline and supplies an estimate across its own samples. |
| 33. Why subtract blue from green and compare green plus blue with twice red? | These are two colour-change directions with coefficients that sum to zero, so equal changes cancel. |
| 34. Why use a Butterworth filter? | It provides a smooth passband response and reduces power outside the target range. |
| 35. Why filter before calculating alpha? | Alpha then balances variability in the chosen band, with less influence from unwanted slow or fast changes. |
| 36. What is zero-phase filtering? | Forward and backward filtering avoids shifting the signal in time and needs future samples. |
| 37. How does overlap-add work? | Add block samples from every valid block at the same original time index. |
| 38. Why use an FFT after POS? | POS gives a waveform. The FFT measures which rates of repetition carry power in it. |
| 39. Why use a Hann taper? | It reduces the sudden cut at the ends and thereby reduces leakage to other bins. |
| 40. Why use a 20-second window with a 10-second stride? | Twenty seconds gives multiple cycles and useful bin spacing. Advancing ten seconds gives more frequent estimates with shared samples. |
| 41. Does a 0.01 Hz grid give 0.01 Hz native resolution? | No. Native spacing is FPS divided by retained sample count. The grid samples the interpolated curve. |
| 42. What is spectral concentration? | The share of native in-band power near a valid dominant peak. |
| 43. Why weight the spectra? | Focused spectra get extra influence, bounded so they cannot dominate purely from the concentration score. |
| 44. How are the spectra combined? | At each common frequency, sum each group's normalized mass times its normalized group weight. |
| 45. Why look for evidence from at least two groups? | This requires some simultaneous support from more than one group. Shared interference can still pass. |
| 46. What if the largest power is at the band edge? | The video estimate is unavailable for that window. |
| 47. What if a harmonic is flagged? | The diagnostic is saved and the chosen BPM remains if the other validity checks pass. |
| 48. Why multiply frequency by 60? | The FFT uses cycles per second and BPM counts beats per minute. |
| 49. Why seal predictions before opening contact data? | It keeps the reference from influencing the prediction and lets evaluation check that the window plan and rates stayed fixed. |
| 50. What is the reference heart rate? | The strongest supported FFT rate from the contact waveform over the matching time window. |
| 51. Why is clock synchronization important? | Errors can include differences in which physical moments the devices measured. |
| 52. Why report MAE first? | It reports the average error size in the same unit as heart rate, BPM. |
| 53. Why report coverage alongside MAE? | MAE uses matched pairs. Coverage shows how often the planned windows actually received predictions. |
| 54. What did the selected demonstration show? | On the primary grid, five predictions matched a supported reference, with 3.56 BPM MAE and three within 5 BPM. |
| 55. What does the 5.40 BPM figure describe? | Pooled primary MAE over 21 supported windows across five development recordings, out of 23 planned. |
| 56. What is the main technical contribution? | The implementation joins independent spatial patches into fixed soft colour histories, estimates rates from their spectra, and audits support and exact-window evaluation. |
| 57. What are the main limitations? | Motion, lighting, background, shared periodic interference, small development scope, overlapping windows, unverified physical synchronization and offline filtering. |
| 58. How could this be improved? | For research, test on independent participants with hardware-synchronized reference data and controlled motion and lighting. For live use, evaluate filters that can run with past samples and measure the latency and accuracy trade-off. |

## 17. Final revision summary

### 30-second explanation

This project estimates heart rate from tiny colour changes in video. It divides each frame into small patches, measures their colours and pools similar patches into eight colour histories. POS combines each history into a possible pulse signal. An FFT measures the repeating rates, and a weighted average of the spectra gives one peak per supported 20-second window. The code converts that peak to BPM and compares sealed predictions with a separate contact waveform.

### Two-minute explanation

Each heartbeat can change how much light blood absorbs, so skin can show a tiny repeating change in camera RGB. We start with native, time-stamped frames. SLIC divides each full frame into roughly 150 nearby colour patches, and we calculate the original average RGB and pixel area of each patch. The patch labels are local to a frame. To build histories over time, we fit up to eight representative colour proportions from the first two seconds. Those centres stay fixed. A region can give some of its pixel-area weight to several groups, yielding one red, green and blue time series per group.

POS divides each channel by its local average in sliding 1.6-second blocks. It makes two colour differences, filters them in a pulse-rate band, scales one by the ratio of their spreads, and sums them. We centre and overlap-add the blocks, then filter the supported trace again. An FFT measures the evidence at different repetition rates over each supported 20-second interval. We interpolate the group spectra to one grid and combine power at each frequency, giving more weight to groups whose power gathers near a clear peak. At least two groups must share enough time support. If the strongest combined peak passes the checks, we multiply its frequency by 60.

The optional evaluator independently estimates BPM from contact PPG over the same declared windows. On the selected recording the primary MAE was 3.56 BPM across five matched windows. The five-recording development summary was 5.40 BPM across 21 matched windows. The windows overlap, and independent-subject validation and physical synchronization remain open.

### Pipeline cheat sheet

| Step | Remember |
| --- | --- |
| 1. Decode | Record each full frame and its native and nominal times. |
| 2. SLIC | Group nearby pixels into connected Lab colour patches. |
| 3. RGB | Average the original pixels in each patch and save its area. |
| 4. Group | Fit fixed colour proportions and assign fractional memberships. |
| 5. Time series | Pool patch RGB by area and membership for each group and frame. |
| 6. POS | Normalize RGB, filter two projections, balance and combine them, and record usable samples. |
| 7. FFT | Find power over frequencies from each supported group in each window. |
| 8. Combine | Average the normalized power values at matching frequencies. |
| 9. BPM | Validate the strongest peak, multiply Hz by 60 and seal the predictions. |
| 10. Evaluate | Compute contact FFT rates on the exact declared windows and summarize errors and coverage. |

### Formula cheat sheet

```text
Nominal frame time = frame index / FPS
Patch RGB = sum of original RGB values / pixel count
Chromaticity q = RGB / (R + G + B)
Squared prototype distance = sum of squared differences in q
Soft membership ∝ exp(−squared distance / (2 × sigma²))
Normalize memberships across prototypes for each patch
Pooling weight = patch pixel area × membership
Group RGB = sum(weight × patch RGB) / sum(weight)
Normalized channel = channel reading / its block mean
X = G − B      Y = G + B − 2R
alpha = std(filtered X) / std(filtered Y)
POS block = filtered X + alpha × filtered Y, then subtract its block mean
Native FFT bin spacing = FPS / number of retained samples
In-band mass = in-band bin power / sum of in-band bin powers
Concentration = native mass within ±0.10 Hz of valid dominant peak
Raw group weight = 1 + concentration
Group weight = raw group weight / sum of all raw group weights
Combined mass at f = sum over groups of (group weight × group mass at f)
BPM = 60 × peak frequency in Hz
Error = predicted BPM − reference BPM
MAE = mean(abs(error))     MSE = mean(error²)
RMSE = sqrt(MSE)           Signed bias = mean(error)
Coverage = predicted windows / planned windows
```

### Parameter cheat sheet

| Part | Numbers to remember |
| --- | --- |
| SLIC | Target 150, compactness 10, 10 rounds, connectivity cleanup 25%. |
| Colour grouping | First 2 seconds, up to 8 centres, sigma 0.025, minimum group area 0.5%. |
| POS | 1.6-second blocks, one-frame step, 0.7–3.5 Hz, order 3 then order 2, trim 15 samples from filter ends for admission. |
| FFT | 20-second windows, 10-second stride, anchors 0 and 1 seconds, 80% contiguous interior and complete RGB per group. |
| Aggregation and peak | Common grid step 0.01 Hz, concentration radius 0.10 Hz, at least 2 groups sharing at least 60% of the target window. |
| Reference and evaluation | Contact gap at most 0.25 s, BPM = Hz × 60, within 5 BPM inclusive. |
