"""Helpers for deriving quaternary voltage windows and thresholds."""

from __future__ import annotations

from typing import Sequence


def uniform_symbol_windows(
    vdd: float,
    levels: int = 4,
    guard_band_ratio: float = 0.1,
) -> tuple[tuple[float, float], ...]:
    """
    Compute evenly spaced symbol windows across [0, vdd].

    guard_band_ratio applies to each side of a level slot.
    For slot size S, effective window is [start + S*r, end - S*r].
    """
    if levels != 4:
        raise ValueError("This helper currently supports only 4 levels")
    if vdd <= 0:
        raise ValueError("vdd must be positive")
    if not (0 <= guard_band_ratio < 0.5):
        raise ValueError("guard_band_ratio must be in [0, 0.5)")

    slot = vdd / float(levels)
    margin = slot * guard_band_ratio
    windows = []
    for i in range(levels):
        start = i * slot
        end = start + slot
        windows.append((start + margin, end - margin))
    return tuple(windows)


def decision_thresholds(windows: Sequence[tuple[float, float]]) -> tuple[float, ...]:
    """Threshold voltages between adjacent symbol windows."""
    if len(windows) != 4:
        raise ValueError("Expected 4 windows")
    thresholds = []
    for i in range(3):
        left_hi = windows[i][1]
        right_lo = windows[i + 1][0]
        if right_lo <= left_hi:
            raise ValueError("Windows overlap or touch; no valid threshold")
        thresholds.append((left_hi + right_lo) / 2.0)
    return tuple(thresholds)


def noise_margin(windows: Sequence[tuple[float, float]]) -> float:
    """Return minimum distance from window edge to nearest threshold gap."""
    if len(windows) != 4:
        raise ValueError("Expected 4 windows")
    gaps = []
    for i in range(3):
        left_hi = windows[i][1]
        right_lo = windows[i + 1][0]
        if right_lo <= left_hi:
            return 0.0
        gaps.append(right_lo - left_hi)
    return min(gaps) / 2.0
