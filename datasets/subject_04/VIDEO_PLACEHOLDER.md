# Supply the demonstration video

Place the original authorized `vid.avi` at `datasets/subject_04/vid.avi` and its corresponding contact file at `datasets/subject_04/ground_truth.txt`.

The saved run decoded **2,016 frames** at **640 × 480** and **29.505479 FPS** using Windows Media Foundation. The nominal duration was **68.326 seconds** and the decoder timestamps spanned **68.292 seconds**. [Saved decoder metadata](../../results/subject_04/stage01_video_extraction/video_metadata.json)

Use the Dataset 2 download and contact information on the official UBFC-rPPG page, or use an authorized copy you already have. `subject_04` is a local project label. Identify the exact video by comparing its SHA-256 with `input_sha256` in the saved provenance and verify the paired contact file against `reference_sha256` in the evaluation receipt. [Official UBFC-rPPG access page](https://sites.google.com/view/ybenezeth/ubfcrppg) · [Video provenance](../../results/subject_04/complete_pipeline/provenance.json) · [Evaluation receipt](../../results/subject_04/stage10_evaluation/evaluation_receipt.json)

You can also supply another authorized recording and its own paired reference. Use a fixed-resolution clip with regular Media Foundation timestamps, frame count and FPS metadata, and at least one complete 20-second window. Its output will describe that recording.

From the repository root in PowerShell, after [installing the dependencies](../../README.md#install), run both commands.

```powershell
.\.venv\Scripts\python.exe main.py --video datasets/subject_04/vid.avi --output results/new_run --save-visuals
.\.venv\Scripts\python.exe main.py evaluate --predictions results/new_run --reference datasets/subject_04/ground_truth.txt --save-visuals
```

Use a fresh output path each time you run prediction. Evaluation writes to the prediction run's `stage10_evaluation/` directory by default.
