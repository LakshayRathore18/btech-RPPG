"""Evaluate sealed predictions against the contact waveform on exact windows."""
from collections import defaultdict
from hashlib import sha256
from math import ceil, fsum, sqrt
from pathlib import Path

import numpy as np
from scipy.signal import detrend, find_peaks

import config as cfg
from utils.file_handling import (WINDOW_KEY, digest, fresh_directory, load_frozen_predictions,
                                 write_csv, write_json)


def parse_reference(text):
    lines = text.splitlines()
    if len(lines) != 3:
        raise ValueError("Expected three whitespace-delimited numeric rows")
    waveform, unused_hr, timestamps = [np.array([float(token) for token in row.split()]) for row in lines]
    if len(waveform) < 2 or not len(waveform) == len(unused_hr) == len(timestamps):
        raise ValueError("Reference rows must be equal in length with at least two samples")
    if (not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0) or
            timestamps[-1] <= timestamps[0]):
        raise ValueError("Reference timestamps must be finite, nondecreasing and span a positive interval")
    cadence = np.median(np.diff(np.unique(timestamps)))
    if not cfg.REFERENCE_CADENCE[0] <= cadence <= cfg.REFERENCE_CADENCE[1]:
        raise ValueError("Reference timestamps must be in seconds with a supported median cadence")
    samples = defaultdict(list)
    for time, value in zip(timestamps - timestamps[0], waveform, strict=True):
        samples[time].append(value)
    clock = np.array(list(samples))
    values = np.array([fsum(group) / len(group) if np.isfinite(group).all() else np.nan
                       for group in samples.values()])
    fs = float(1 / np.median(np.diff(clock)))
    metadata = dict(contact_origin_seconds=float(timestamps[0]), contact_samples=len(timestamps),
                    duplicate_excess_samples=len(timestamps) - len(clock), resample_hz=fs)
    return clock, values, fs, metadata


def contact_fft(clock, waveform, start, end, fs):
    if start < clock[0] or end > clock[-1]:
        return None, "outside_reference_support", None
    left = np.searchsorted(clock, start, side="right") - 1
    right = np.searchsorted(clock, end, side="left") + 1
    gap = float(np.diff(clock[left:right]).max())
    if gap > cfg.REFERENCE_MAX_GAP:
        return None, "reference_gap_exceeds_limit", gap
    if not np.isfinite(waveform[left:right]).all():
        return None, "nonfinite_waveform_in_support", gap
    uniform = start + np.arange(ceil((end - start) * fs)) / fs
    uniform = uniform[uniform < end]
    values = np.interp(uniform, clock[left:right], waveform[left:right])
    signal = detrend(values)
    frequency = np.fft.rfftfreq(len(uniform), 1 / fs)
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))**2
    band = (frequency >= cfg.BAND_HZ[0]) & (frequency <= cfg.BAND_HZ[1])
    fp, bp = frequency[band], power[band]
    band_power = float(bp.sum())
    if np.ptp(values) == 0 or not band_power:
        return None, "flat_or_no_power", gap
    if band_power / float(power.sum()) < cfg.REFERENCE_MIN_BAND_FRACTION:
        return None, "low_band_fraction", gap
    candidates = find_peaks(np.r_[-np.inf, bp, -np.inf])[0] - 1
    peaks = []
    separation = cfg.REFERENCE_PEAK_SEPARATION_BINS * (fs / len(uniform))
    for i in sorted(candidates, key=lambda j: bp[j], reverse=True):
        if all(abs(fp[i] - fp[j]) >= separation - cfg.REFERENCE_PEAK_TOLERANCE for j in peaks):
            peaks.append(i)
        if len(peaks) == 2:
            break
    if len(peaks) == 2 and bp[peaks[1]] / bp[peaks[0]] >= cfg.REFERENCE_COMPETING_POWER:
        return None, "competing_peaks", gap
    return (float(fp[peaks[0]] * cfg.BPM_PER_HZ), "supported", gap) if peaks else (None, "no_spectral_peak", gap)


def evaluation_metrics(rows):
    metrics = []
    for grid, _ in cfg.GRID_ANCHORS:
        selected = [row for row in rows if row["grid"] == grid]
        errors = [row["signed_error_bpm"] for row in selected if row["signed_error_bpm"] is not None]
        count, total = len(errors), len(selected)
        predicted = sum(row["predicted_bpm"] is not None for row in selected)
        supported = sum(row["reference_bpm"] is not None for row in selected)
        within = sum(abs(e) <= cfg.WITHIN_BPM for e in errors)
        metrics.append(dict(grid=grid, planned=total, predicted=predicted, reference_supported=supported,
                            jointly_supported=count, within_5_bpm=within,
                            prediction_coverage=predicted / total if total else None,
                            reference_coverage=supported / total if total else None,
                            within_5_fraction_joint=within / count if count else None,
                            within_5_fraction_planned=within / total if total else None,
                            mae_bpm=fsum(abs(e) for e in errors) / count if count else None,
                            rmse_bpm=sqrt(fsum(e**2 for e in errors) / count) if count else None,
                            bias_bpm=fsum(errors) / count if count else None))
    return metrics


def evaluate(run, reference, output, save_visuals=False):
    print("[10/10] Evaluation against the contact waveform", flush=True)
    run, reference = Path(run), Path(reference)
    # Load and verify all prediction inputs before reading any reference bytes.
    plan, rows = load_frozen_predictions(run)
    seal_path = run / "complete_pipeline/prediction_receipt.json"
    receipt_sha = digest(seal_path)
    output = fresh_directory(output)
    raw = reference.read_bytes()
    clock, waveform, fs, metadata = parse_reference(raw.decode("utf-8-sig"))
    origin = plan["decoder_origin_seconds"]
    evaluated = []
    for row in rows:
        start, end = float(row["start_seconds"]) - origin, float(row["end_seconds"]) - origin
        target, reason, gap = contact_fft(clock, waveform, start, end, fs)
        prediction = row["predicted_bpm"]
        signed = prediction - target if prediction is not None and target is not None else None
        evaluated.append({field: row[field] for field in (*WINDOW_KEY, "window_center_seconds",
                                                          "predicted_bpm", "reason")} |
                         dict(contact_start_seconds=start, contact_end_seconds=end, reference_bpm=target,
                              reference_status=reason, maximum_reference_gap_seconds=gap,
                              signed_error_bpm=signed,
                              absolute_error_bpm=abs(signed) if signed is not None else None))
    if digest(seal_path) != receipt_sha or load_frozen_predictions(run) != (plan, rows):
        raise ValueError("Frozen predictions changed during evaluation")
    metrics = evaluation_metrics(evaluated)
    write_csv(output / "evaluation_windows.csv", evaluated, tuple(evaluated[0]))
    write_csv(output / "evaluation_metrics.csv", metrics, tuple(metrics[0]))
    if save_visuals:
        from utils.visualization import save_evaluation_visuals
        save_evaluation_visuals(output, evaluated, metrics)
    write_json(output / "evaluation_receipt.json", metadata | dict(
        reference_name=reference.name, reference_sha256=sha256(raw).hexdigest(), decoder_origin_seconds=origin,
        alignment="first-timestamp rebased nominal-zero with physical synchronization unverified",
        prediction_receipt_sha256=receipt_sha,
        evaluation_metrics_sha256=digest(output / "evaluation_metrics.csv"),
        evaluation_windows_sha256=digest(output / "evaluation_windows.csv")))
    return metrics
