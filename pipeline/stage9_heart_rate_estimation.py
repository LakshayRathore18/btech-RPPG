"""Select the strongest admissible peak and preserve explicit abstentions."""
import numpy as np
from scipy.signal import find_peaks

import config as cfg


def select_peak(frequency, power, edge_guard=0.):
    best = int(np.argmax(power))
    tied = int(np.isclose(power, power[best], rtol=cfg.PEAK_TIE_RTOL, atol=0).sum())
    local = [i for i in find_peaks(power)[0] if
             frequency[0] + edge_guard < frequency[i] < frequency[-1] - edge_guard]
    top = []
    for i in sorted(local, key=lambda i: (-power[i], i)):
        if all(abs(frequency[i] - frequency[j]) >= cfg.PEAK_SEPARATION_HZ - cfg.TOLERANCE for j in top):
            top.append(i)
        if len(top) == 3:
            break
    edge = frequency[best] <= frequency[0] + edge_guard or frequency[best] >= frequency[-1] - edge_guard
    reason = ("tied_dominant_bins" if tied > 1 else "band_edge" if edge else
              "no_interior_dominant_peak" if best not in local else "")
    harmonic = not reason and any(
        i != best and power[i] >= cfg.HARMONIC_POWER_FRACTION * power[best]
        and min(abs(frequency[i] - frequency[best] / 2), abs(frequency[i] - 2 * frequency[best]))
        <= max(cfg.PEAK_SEPARATION_HZ, edge_guard * 2, frequency[1] - frequency[0]) for i in local
    )
    return dict(predicted_bpm=None if reason else float(cfg.BPM_PER_HZ * frequency[best]),
                peak_hz=float(frequency[best]), peak_mass=float(power[best]), reason=reason,
                tied_bins=tied, top_bpm=[float(cfg.BPM_PER_HZ * frequency[i]) for i in top],
                harmonic_ambiguous=bool(harmonic))


def estimate(window, aggregate, eligible):
    result = dict(predicted_bpm=None, peak_hz=None, peak_mass=None, reason=aggregate.reason,
                  harmonic_ambiguous=False)
    if aggregate.power is not None:
        result.update(select_peak(cfg.GRID, aggregate.power, aggregate.edge_guard))
        if aggregate.reason:
            result.update(predicted_bpm=None, reason=aggregate.reason)
    return window.key() | dict(window_center_seconds=(window.start + window.end) / 2,
                               eligible_groups=eligible, coverage=aggregate.coverage,
                               covered_seconds=aggregate.covered_seconds) | result
