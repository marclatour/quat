"""Quaternary crossbar simulation for matrix-vector multiply."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence


@dataclass
class QuatCrossbar:
    """Crossbar with quaternary conductance states per cell."""

    rows: int
    cols: int
    conductance_levels: tuple[float, float, float, float] | None = None
    v_ref: float = 1.0
    rng: random.Random | None = None

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if self.rng is None:
            self.rng = random.Random()
        if self.conductance_levels is None:
            self.conductance_levels = (1e-6, 2e-6, 3e-6, 4e-6)
        else:
            self.conductance_levels = tuple(float(g) for g in self.conductance_levels)
        if len(self.conductance_levels) != 4:
            raise ValueError("conductance_levels must contain 4 values")
        if any(g <= 0 for g in self.conductance_levels):
            raise ValueError("conductance_levels must be positive")
        self.weights: list[list[int]] = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

    def set_weights(self, weights: Sequence[Sequence[int]]) -> None:
        rows = [list(row) for row in weights]
        if len(rows) != self.rows or any(len(row) != self.cols for row in rows):
            raise ValueError(f"Expected weights shape {(self.rows, self.cols)}")
        for row in rows:
            for symbol in row:
                if symbol not in (0, 1, 2, 3):
                    raise ValueError("weights must be quaternary symbols in [0, 3]")
        self.weights = rows

    def conductance_matrix(self, noise_sigma: float = 0.0) -> list[list[float]]:
        matrix: list[list[float]] = []
        for row in self.weights:
            current_row = []
            for symbol in row:
                g = self.conductance_levels[symbol]
                if noise_sigma > 0:
                    g = max(1e-12, g + self.rng.gauss(0.0, noise_sigma))
                current_row.append(g)
            matrix.append(current_row)
        return matrix

    def mvm(self, input_symbols: Sequence[int], noise_sigma: float = 0.0) -> list[float]:
        """Compute row currents for crossbar MVM."""
        x = list(input_symbols)
        if len(x) != self.cols:
            raise ValueError(f"Expected input length {self.cols}, got {len(x)}")
        if any(symbol not in (0, 1, 2, 3) for symbol in x):
            raise ValueError("input_symbols must be in [0, 3]")

        voltages = [(symbol / 3.0) * self.v_ref for symbol in x]
        g = self.conductance_matrix(noise_sigma=noise_sigma)
        currents: list[float] = []
        for row in g:
            currents.append(
                sum(conductance * voltage for conductance, voltage in zip(row, voltages))
            )
        return currents
