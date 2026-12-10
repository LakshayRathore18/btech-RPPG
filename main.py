"""Command line for prediction and separate contact-waveform evaluation."""
import argparse
from csv import Error as CsvError
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import scipy

import config as cfg
from pipeline.stage01_video_extraction import video_frames
from pipeline.stage02_superpixel_segmentation import segment_frame
from pipeline.stage03_rgb_extraction import reduce_rgb
from pipeline.stage04_colour_grouping import calibrate, memberships
from pipeline.stage05_temporal_signals import build_signals
from pipeline.stage06_pos_signal_extraction import extract_pos
from pipeline.stage07_frequency_analysis import plan_windows, window_spectrum
from pipeline.stage08_spectral_aggregation import aggregate_spectra
from pipeline.stage09_heart_rate_estimation import estimate
from utils.file_handling import (PREDICTION_FIELDS, WINDOW_KEY, digest, freeze_predictions,
                                 fresh_directory, write_csv, write_json)


STAGE_NAMES = (
    "stage01_video_extraction", "stage02_superpixel_segmentation", "stage03_rgb_extraction",
    "stage04_colour_grouping", "stage05_temporal_signals", "stage06_pos_signal_extraction",
    "stage07_frequency_analysis", "stage08_spectral_aggregation", "stage09_heart_rate_estimation"
)


def announce(stage, details=""):
    print(f"[{stage}/9] {STAGE_NAMES[stage - 1].split('_', 1)[1].replace('_', ' ').capitalize()} {details}",
          flush=True)


def extract_video(path, visuals):
    frames, clock, counts, sizes, samples = [], [], [], [], []
    max_error = 0.
    before = path.stat()
    provenance = dict(input_name=path.name, input_bytes=before.st_size, input_sha256=digest(path))
    with closing(video_frames(path)) as source:
        for frame, info in source:
            if not frames:
                announce(2)
                announce(3, "(streamed with decoding and segmentation)")
                sample_indices = set(np.linspace(0, info["header_frames"] - 1, 5, dtype=int))
            labels, size = segment_frame(frame)
            area, rgb, error = reduce_rgb(frame, labels)
            index = info["index"]
            frames.append((rgb, area))
            clock.append((info["decoder_seconds"], info["nominal_seconds"]))
            counts.append(len(area))
            sizes.append(size)
            max_error = max(error, max_error)
            if visuals and index in sample_indices:
                samples.append((index, info["decoder_seconds"], frame.copy(),
                                labels if not samples else None))
            if (index + 1) % 150 == 0:
                print(f"  {index + 1}/{info['header_frames']} frames processed", flush=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Video changed during extraction")
    height, width = frame.shape[:2]
    clock = np.asarray(clock)
    meta = dict(fps=info["fps"], width=width, height=height, header_frames=info["header_frames"],
                decoded_frames=len(frames), decoder=info["decoder"],
                nominal_duration_seconds=len(frames) / info["fps"],
                first_decoder_seconds=float(clock[0, 0]), last_decoder_seconds=float(clock[-1, 0]),
                decoder_timestamp_span_seconds=float(clock[-1, 0] - clock[0, 0]),
                max_rgb_conservation_error=max_error)
    return frames, clock, meta, counts, sizes, samples, provenance


def predict_windows(windows, clock, signals, pulses, fps):
    """Return window rows, per-group spectral results, and aggregate results."""
    rows, groups, aggregates = [], [], []
    observed = signals.valid
    for window in windows:
        outcomes = [window_spectrum(window, pulse, observed[:, group], fps)
                    for group, pulse in enumerate(pulses)]
        items = {group: (spectrum, span) for group, (_, spectrum, span) in enumerate(outcomes)
                 if spectrum is not None}
        aggregate = aggregate_spectra(window, clock, items)
        groups.append(outcomes)
        aggregates.append(aggregate)
        rows.append(estimate(window, aggregate, len(items)))
    return rows, groups, aggregates


def save_group_tables(paths, frames, clock, centres, signals):
    write_csv(paths[3] / "prototypes.csv",
              (dict(group=g, q_r=c[0], q_g=c[1], q_b=c[2]) for g, c in enumerate(centres)),
              ("group", "q_r", "q_g", "q_b"))
    temporal = (dict(frame=i, seconds=t, group=g, r=colour[0], g=colour[1], b=colour[2],
                     area_px=signals.area[i, g], effective_regions=signals.effective_regions[i, g],
                     valid=bool(np.isfinite(colour).all()), valid_frame_area=signals.frame_area_fraction[i],
                     excluded_pixels=signals.excluded_pixels[i])
                for i, t in enumerate(clock[:, 0]) for g, colour in enumerate(signals.rgb[i]))
    write_csv(paths[4] / "temporal_rgb.csv", temporal,
              ("frame", "seconds", "group", "r", "g", "b", "area_px", "effective_regions", "valid",
               "valid_frame_area", "excluded_pixels"))
    spatial = (
        dict(frame=i, seconds=clock[i, 0], region=r, area_px=int(pixels),
             r=colour[0], g=colour[1], b=colour[2])
        for i, (rgb, area) in enumerate(frames)
        for r, (pixels, colour) in enumerate(zip(area, rgb, strict=True))
    )
    write_csv(paths[2] / "superpixel_rgb.csv", spatial, ("frame", "seconds", "region", "area_px", "r", "g", "b"))
    membership_fields = tuple(f"group_{g}" for g in range(len(centres)))

    def weights_for(rgb):
        positive = rgb.sum(axis=1) > 0
        weights = np.full((len(rgb), len(centres)), np.nan)
        weights[positive] = memberships(rgb[positive], centres)
        return weights, positive

    def membership_rows():
        for i, (rgb, _) in enumerate(frames):
            weights, positive = weights_for(rgb)
            for region, weight in enumerate(weights):
                yield (dict(frame=i, seconds=clock[i, 0], region=region,
                            eligible=bool(positive[region] and len(centres))) |
                       dict(zip(membership_fields, weight, strict=True)))

    write_csv(paths[3] / "superpixel_membership.csv", membership_rows(),
              ("frame", "seconds", "region", "eligible", *membership_fields))
    return weights_for(frames[0][0])[0]


def save_spectral_tables(paths, windows, groups, aggregates):
    spectra, weights, native, combined = [], [], {}, {}
    for window, outcomes, aggregate in zip(windows, groups, aggregates, strict=True):
        tag = f"{window.grid}_{window.index}"
        for group, (status, spectrum, span) in enumerate(outcomes):
            spectra.append(window.key() | dict(group=group, status=status, interior_first=span.start,
                                               interior_stop=span.stop,
                                               dominant_hz=spectrum.peak["peak_hz"] if spectrum else None,
                                               peak_status=spectrum.peak["reason"] if spectrum else None,
                                               peak_mass=spectrum.peak["peak_mass"] if spectrum else None,
                                               band_power=spectrum.band_power if spectrum else None,
                                               spacing_hz=spectrum.spacing if spectrum else None))
            weight = aggregate.weights.get(group)
            weights.append(window.key() | dict(group=group,
                           concentration=spectrum.concentration if spectrum else None, weight=weight))
            if spectrum:
                native[f"{tag}_group_{group}"] = np.stack((spectrum.frequency, spectrum.density, spectrum.mass))
                if weight is not None:
                    combined[f"{tag}_weighted_group_{group}"] = weight * spectrum.common
        if aggregate.power is not None:
            combined[f"{tag}_aggregate"] = aggregate.power
    write_csv(paths[6] / "spectral_peaks.csv", spectra,
              (*WINDOW_KEY, "group", "status", "interior_first", "interior_stop", "dominant_hz",
               "peak_status", "peak_mass", "band_power", "spacing_hz"))
    write_csv(paths[7] / "spectral_weights.csv", weights, (*WINDOW_KEY, "group", "concentration", "weight"))
    np.savez_compressed(paths[6] / "native_spectra.npz", **native)
    np.savez_compressed(paths[7] / "weighted_spectra.npz", grid_hz=cfg.GRID, **combined)


def predict(video, output, save_visuals, *, primary_only=False):
    announce(1)
    frames, clock, meta, counts, sizes, samples, provenance = extract_video(video, save_visuals)
    fps = meta["fps"]
    windows, tails = plan_windows(clock, fps, primary_only=primary_only)
    if not windows:
        raise ValueError("The native timeline contains no complete 20-second window with matching clock membership")
    paths = [output / name for name in STAGE_NAMES]
    complete = output / "complete_pipeline"
    for folder in [*paths, complete]:
        folder.mkdir()
    write_json(paths[0] / "video_metadata.json", meta)
    write_csv(paths[0] / "frame_timestamps.csv",
              (dict(frame=i, decoder_seconds=c[0], nominal_seconds=c[1]) for i, c in enumerate(clock)),
              ("frame", "decoder_seconds", "nominal_seconds"))
    write_csv(paths[1] / "superpixel_counts.csv",
              (dict(frame=i, seconds=clock[i, 0], count=n, region_size_px=s) for i, (n, s) in
               enumerate(zip(counts, sizes, strict=True))), ("frame", "seconds", "count", "region_size_px"))
    announce(4)
    centres, count = calibrate(frames, clock[:, 0])
    write_json(paths[3] / "calibration.json",
               dict(prototype_count=len(centres), calibration_frames=count, calibration_seconds=cfg.CALIBRATION_SECONDS))
    announce(5)
    signals = build_signals(frames, centres, meta["width"] * meta["height"])
    membership = save_group_tables(paths, frames, clock, centres, signals)
    announce(6)
    diagnostic_start = windows[0].first + (windows[0].stop - windows[0].first) // 2 if save_visuals else None
    pulses = [extract_pos(values, fps, diagnostic_start=diagnostic_start) for values in
              np.moveaxis(signals.rgb, 1, 0)]
    np.savez_compressed(paths[5] / "pulse_signals.npz", seconds=clock[:, 0],
                        overlap_added=np.stack([p.overlap_added for p in pulses], axis=1) if pulses else np.empty((len(clock), 0)),
                        **{f"group_{g}_{key}": getattr(pulse, key) for g, pulse in enumerate(pulses)
                           for key in ("filtered", "count", "status", "edge", "admission")})
    announce(7)
    announce(8, "(applied to each eligible window)")
    rows, groups, aggregates = predict_windows(windows, clock, signals, pulses, fps)
    save_spectral_tables(paths, windows, groups, aggregates)
    announce(9)
    write_csv(paths[8] / "predictions.csv", rows, PREDICTION_FIELDS)
    summary = {}
    for grid, _ in cfg.GRID_ANCHORS:
        local = [r for r in rows if r["grid"] == grid]
        estimates = [r["predicted_bpm"] for r in local if r["predicted_bpm"] is not None]
        summary[grid] = dict(planned=len(local), resolved=len(estimates), abstentions=len(local) - len(estimates),
                             coverage=len(estimates) / len(local) if local else None,
                             median_bpm=float(np.median(estimates)) if estimates else None)
    write_json(paths[8] / "summary.json", summary)
    write_json(complete / "window_plan.json", dict(windows=[w.key() for w in windows], excluded_windows=tails,
                                                  fps=fps, decoder_origin_seconds=float(clock[0, 0])))
    write_json(complete / "provenance.json", provenance | dict(
        save_visuals=save_visuals, primary_only=primary_only, python=platform.python_version(), opencv=cv2.__version__,
        numpy=np.__version__, scipy=scipy.__version__, video=meta,
        config_sha256=digest(Path(__file__).with_name("config.py")),
        configuration={name: value.tolist() if isinstance(value, np.ndarray) else value
                       for name, value in vars(cfg).items() if name.isupper()}))
    if save_visuals:
        from utils.visualization import save_prediction_visuals
        first = samples[0][0]
        save_prediction_visuals(paths, complete, samples, frames[first], clock, centres, membership,
                                signals, pulses, windows, rows, groups, aggregates, fps)
    freeze_predictions(output)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("predict", "evaluate"), default="predict")
    parser.add_argument("--video", type=Path, help="Video input for prediction")
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--predictions", type=Path, help="Completed prediction run directory")
    parser.add_argument("--reference", type=Path, help="Three-row contact file for evaluation")
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--primary-only", action="store_true", help="Use only the primary window grid")
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            if args.video is None or args.predictions is not None or args.reference is not None:
                parser.error("prediction requires --video. Use evaluate to supply a reference.")
            video = args.video.resolve(strict=True)
            if not video.is_file():
                raise ValueError("Video must be a file")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = fresh_directory(args.output or Path(__file__).parent / "results" / f"{video.stem}_{stamp}")
            predict(video, output, args.save_visuals, primary_only=args.primary_only)
        else:
            if args.predictions is None or args.reference is None or args.video is not None or args.primary_only:
                parser.error("evaluation requires --predictions and --reference")
            from pipeline.stage10_evaluation import evaluate
            output = args.output or args.predictions / "stage10_evaluation"
            evaluate(args.predictions, args.reference, output, args.save_visuals)
    except (OSError, ValueError, RuntimeError, KeyError, CsvError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Results saved to {output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
