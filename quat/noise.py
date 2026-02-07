"""Symbol windows, noise contracts, and readout simulation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class SymbolWindow:
    """Defines valid voltage windows for the 4 quaternary symbols."""

    windows: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.windows) != 4:
            raise ValueError("Expected exactly 4 symbol windows")
        previous_hi = -math.inf
        for lo, hi in self.windows:
            if lo >= hi:
                raise ValueError(f"Invalid window ({lo}, {hi})")
            if lo <= previous_hi:
                raise ValueError("Windows must be strictly increasing and non-overlapping")
            previous_hi = hi

    @classmethod
    def uniform(cls, v_min: float, v_max: float, guard_band: float = 0.0) -> "SymbolWindow":
        """Build four evenly spaced windows across [v_min, v_max]."""
        if v_min >= v_max:
            raise ValueError("v_min must be smaller than v_max")
        if guard_band < 0:
            raise ValueError("guard_band must be non-negative")

        span = v_max - v_min
        slot = span / 4.0
        if guard_band * 2 >= slot:
            raise ValueError("guard_band is too large for the selected range")

        windows = []
        for idx in range(4):
            base_lo = v_min + idx * slot
            base_hi = base_lo + slot
            windows.append((base_lo + guard_band, base_hi - guard_band))
        return cls(tuple(windows))

    def encode(self, symbol: int) -> float:
        """Nominal center voltage for a quaternary symbol."""
        if symbol not in (0, 1, 2, 3):
            raise ValueError("symbol must be in [0, 3]")
        lo, hi = self.windows[symbol]
        return (lo + hi) / 2.0

    def decode(self, voltage: float) -> int:
        """Map a voltage to a symbol if it falls inside a valid window."""
        for symbol, (lo, hi) in enumerate(self.windows):
            if lo <= voltage <= hi:
                return symbol
        raise ValueError(f"Voltage {voltage} outside symbol windows")


@dataclass(frozen=True)
class NoiseContract:
    """Bounds for supported analog variability."""

    max_noise_amplitude: float
    max_drift_per_second: float
    temperature_coefficient: float = 0.0

    def validate(self, instantaneous_noise: float, drift_per_second: float) -> None:
        if abs(instantaneous_noise) > self.max_noise_amplitude:
            raise ValueError(
                f"Noise {instantaneous_noise} exceeds contract "
                f"{self.max_noise_amplitude}"
            )
        if abs(drift_per_second) > self.max_drift_per_second:
            raise ValueError(
                f"Drift {drift_per_second} exceeds contract "
                f"{self.max_drift_per_second}"
            )


@dataclass
class NoiseModel:
    """Simple Gaussian + linear drift noise generator."""

    gaussian_sigma: float
    drift_per_second: float = 0.0
    rng: random.Random | None = None

    def __post_init__(self) -> None:
        if self.gaussian_sigma < 0:
            raise ValueError("gaussian_sigma must be non-negative")
        if self.rng is None:
            self.rng = random.Random()

    def sample_noise(self, elapsed_seconds: float = 0.0) -> float:
        gaussian = self.rng.gauss(0.0, self.gaussian_sigma)
        drift = self.drift_per_second * elapsed_seconds
        return float(gaussian + drift)

    def apply(self, voltage: float, elapsed_seconds: float = 0.0) -> float:
        return voltage + self.sample_noise(elapsed_seconds=elapsed_seconds)


def read_with_noise(
    symbol: int,
    symbol_window: SymbolWindow,
    noise_model: NoiseModel,
    noise_contract: NoiseContract | None = None,
    elapsed_seconds: float = 0.0,
) -> int:
    """Encode a symbol, perturb it with noise, and decode."""
    nominal_voltage = symbol_window.encode(symbol)
    noisy_voltage = noise_model.apply(nominal_voltage, elapsed_seconds=elapsed_seconds)
    noise_delta = noisy_voltage - nominal_voltage

    if noise_contract is not None:
        noise_contract.validate(
            instantaneous_noise=noise_delta,
            drift_per_second=noise_model.drift_per_second,
        )
    return symbol_window.decode(noisy_voltage)


def decode_vector(voltages: Sequence[float], symbol_window: SymbolWindow) -> list[int]:
    """Decode multiple voltages into quaternary symbols."""
    return [symbol_window.decode(v) for v in voltages]
