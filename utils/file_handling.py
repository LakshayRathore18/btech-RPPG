"""Run directories, tabular artifacts and prediction integrity receipts."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

WINDOW_KEY = ("grid", "window_index", "start_seconds", "end_seconds", "first_frame", "last_frame")
PREDICTION_FIELDS = (*WINDOW_KEY, "window_center_seconds", "eligible_groups", "coverage",
                     "covered_seconds", "predicted_bpm", "peak_hz", "peak_mass", "reason",
                     "harmonic_ambiguous", "tied_bins", "top_bpm")
_PREDICTIONS_CSV = "stage09_heart_rate_estimation/predictions.csv"
_LEGACY_PREDICTIONS_CSV = "stage9_heart_rate_estimation/predictions.csv"
_RECEIPT_INPUTS = ("complete_pipeline/window_plan.json", "complete_pipeline/provenance.json")


def fresh_directory(path):
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f"Output already exists: {path}. Choose a fresh directory.") from exc
    (path / ".gitignore").write_text("*\n", encoding="utf-8")
    return path


def write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(data)
    return checksum.hexdigest()


def freeze_predictions(run):
    relative = (_PREDICTIONS_CSV, *_RECEIPT_INPUTS)
    write_json(run / "complete_pipeline/prediction_receipt.json",
               {"state": "complete", "reference_accessed": False,
                "sha256": {name: digest(run / name) for name in relative}})


def window_key(row):
    return (row["grid"], int(row["window_index"]), float(row["start_seconds"]),
            float(row["end_seconds"]), int(row["first_frame"]), int(row["last_frame"]))


def load_frozen_predictions(run):
    receipt = read_json(run / "complete_pipeline/prediction_receipt.json")
    checksums = receipt["sha256"]
    # Older runs retain their original receipt and path.
    prediction_path = _PREDICTIONS_CSV if _PREDICTIONS_CSV in checksums else _LEGACY_PREDICTIONS_CSV
    names = {prediction_path, *_RECEIPT_INPUTS}
    if (receipt["state"] != "complete" or receipt["reference_accessed"] is not False
            or set(checksums) != names
            or any(digest(run / name) != checksums[name] for name in names)):
        raise ValueError("Prediction receipt failed integrity validation")
    plan = read_json(run / "complete_pipeline/window_plan.json")
    rows = read_csv(run / prediction_path)
    expected = [window_key(row) for row in plan["windows"]]
    if (len(set(expected)) != len(expected) or [window_key(row) for row in rows] != expected
            or not np.isfinite(plan["decoder_origin_seconds"])):
        raise ValueError("Prediction rows differ from the frozen window plan")
    for row in rows:
        value = float(row["predicted_bpm"]) if row["predicted_bpm"] else None
        if (value is None and not row["reason"]) or (value is not None and
                                                     (not np.isfinite(value) or row["reason"])):
            raise ValueError("Invalid frozen BPM or abstention status")
        row["predicted_bpm"] = value
    return plan, rows
