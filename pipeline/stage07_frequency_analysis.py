"""Native half-open windows, support eligibility and group FFT spectra."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import detrend, periodogram

import config as cfg
from .stage01_video_extraction import validate_clock
from .stage06_pos_signal_extraction import runs
from .stage09_heart_rate_estimation import select_peak


@dataclass(frozen=True)
class Window:
    grid: str
    index: int
    start: float
    end: float
    first: int
    stop: int

    def key(self):
        return dict(grid=self.grid, window_index=self.index, start_seconds=self.start,
                    end_seconds=self.end, first_frame=self.first, last_frame=self.stop - 1)


@dataclass
class Spectrum:
    frequency: np.ndarray
    mass: np.ndarray
    common: np.ndarray
    spacing: float
    concentration: float
    peak: dict
    band_power: float
    density: np.ndarray


def plan_windows(clock, fps, *, primary_only=False):
    validate_clock(clock, fps)
    decoder, nominal = clock.T
    windows, tails = [], []
    anchors = cfg.GRID_ANCHORS[:1] if primary_only else cfg.GRID_ANCHORS
    for grid, anchor in anchors:
        count = int(np.floor((decoder[-1] - anchor) / cfg.STRIDE_SECONDS)) + 1
        for index in range(count):
            start = anchor + index * cfg.STRIDE_SECONDS
            end = start + cfg.WINDOW_SECONDS
            if end > min(decoder[-1], nominal[-1]):
                tails.append(dict(grid=grid, window_index=index, start_seconds=start,
                                  end_seconds=end, reason="incomplete_timeline"))
                continue
            left, stop = np.searchsorted(decoder, (start, end), side="left")
            if (left, stop) != tuple(np.searchsorted(nominal, (start, end), side="left")):
                tails.append(dict(grid=grid, window_index=index, start_seconds=start,
                                  end_seconds=end, reason="clock_window_membership_disagreement"))
                continue
            if stop - left < cfg.MIN_WINDOW_SAMPLES:
                tails.append(dict(grid=grid, window_index=index, start_seconds=start,
                                  end_seconds=end, reason="insufficient_expected_samples"))
                continue
            windows.append(Window(grid, index, start, end, int(left), int(stop)))
    return windows, tails


def _interior(mask, first, stop):
    longest = max(runs(mask[first:stop]), key=lambda s: s.stop - s.start, default=slice(0, 0))
    return slice(first + longest.start, first + longest.stop)


def window_spectrum(window, pulse, observed, fps):
    left, stop = window.first, window.stop
    shared = _interior(pulse.admission, left, stop)
    interior = _interior(pulse.edge >= cfg.EDGE_TRIM, shared.start, shared.stop)
    if not observed[left:stop].all():
        return "incomplete_anchor_rgb", None, interior
    if interior.stop - interior.start < int(np.ceil(cfg.MIN_INTERIOR * (stop - left))):
        return "insufficient_shared_interior", None, interior
    status, spectrum = group_spectrum(pulse.filtered[interior], fps)
    return status, spectrum, interior


def group_spectrum(values, fps):
    if not np.isfinite(values).all():
        return "nonfinite_samples", None
    if len(values) < cfg.MIN_SPECTRAL_SAMPLES:
        return "insufficient_samples", None
    signal = detrend(values, type="linear")
    if not np.isfinite(signal).all():
        return "nonfinite_detrended_signal", None
    if np.std(signal) <= cfg.STD_FLOOR:
        return "constant_or_degenerate", None
    frequency, power = periodogram(signal, fs=fps, window="hann", detrend=False, scaling="density",
                                   nfft=len(values), return_onesided=True)
    if not np.isfinite(power).all():
        return "nonfinite_spectrum", None
    spacing = fps / len(values)
    band = (frequency >= cfg.BAND_HZ[0]) & (frequency <= cfg.BAND_HZ[1])
    freq, band_power = frequency[band], power[band]
    total = float(band_power.sum() * spacing)
    if len(freq) < cfg.MIN_BAND_BINS:
        return "insufficient_band_bins", None
    if total <= max(cfg.BAND_POWER_FLOOR, cfg.BAND_FRACTION_FLOOR * float(power.sum() * spacing)):
        return "near_zero_band_power", None
    mass = band_power / band_power.sum()
    peak = select_peak(freq, mass)
    concentration = (float(np.clip(mass[np.abs(freq - peak["peak_hz"]) <=
                                        cfg.PEAK_RADIUS_HZ + cfg.TOLERANCE].sum(), 0, 1))
                     if not peak["reason"] else 0.)
    common = np.interp(cfg.GRID, freq, mass, left=0, right=0)
    common /= common.sum()
    return "valid_psd", Spectrum(freq, mass, common, spacing, concentration, peak, total, band_power)
