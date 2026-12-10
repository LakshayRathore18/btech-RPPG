"""Bounded, support-aware pooling of common-grid spectral mass."""
from dataclasses import dataclass

import numpy as np

import config as cfg


@dataclass
class Aggregate:
    power: np.ndarray | None
    weights: dict
    coverage: float
    covered_seconds: float
    edge_guard: float
    reason: str


def aggregate_spectra(window, clock, items):
    """Items map group IDs to (spectrum, absolute interior slice)."""
    if len(items) < cfg.MIN_GROUPS:
        return Aggregate(None, {}, 0., 0., 0., "fewer_than_two_eligible_groups")
    ids = sorted(items)
    raw = np.array([cfg.WEIGHT_BASE + items[group][0].concentration for group in ids])
    weights = raw / raw.sum()
    total = np.zeros_like(cfg.GRID)
    contributors = np.zeros(window.stop - window.first, dtype=int)
    for group, weight in zip(ids, weights, strict=True):
        spectrum, span = items[group]
        total += weight * spectrum.common
        contributors[span.start - window.first:span.stop - window.first] += 1

    left, stop = window.first, window.stop
    decoder = clock[:, 0]
    right = np.r_[decoder, window.end][left + 1:stop + 1]
    exposure = np.maximum(0, np.minimum(right, window.end) - np.maximum(decoder[left:stop], window.start))
    covered = 0.
    # Retain the archived single-anchor accumulation order.
    for seconds in exposure[contributors >= cfg.MIN_GROUPS]:
        covered += float(seconds)
    final_weights = dict(zip(ids, map(float, weights), strict=True))
    if not covered:
        return Aggregate(None, final_weights, 0., 0., 0., "no_shared_anchor_support")
    coverage = covered / (window.end - window.start)
    reason = "below_60_percent_target_support" if coverage + cfg.TOLERANCE < cfg.MIN_COVERAGE else ""
    edge_guard = float(np.median([items[group][0].spacing for group in ids]) / 2)
    return Aggregate(total, final_weights, coverage, covered, edge_guard, reason)
