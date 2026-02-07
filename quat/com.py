"""QuatCom — Crossbar CIM, MVM via Kirchhoff's current law.

M×N array of quaternary conductance cells.  Input voltages on rows, currents
sum along columns (Ohm's law + KCL).  Every cell read goes through the noise
contract.  Weights stored as QuatStore operons.  Differential pair encoding
support for signed weight representation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Sequence

import numpy as np

from .bridge import QuatBridgeContract, SnapResult
from .store import Operon, parse_promoter
from .types import validate_quat


@dataclass
class QuatCrossbar:
    """M×N crossbar with quaternary conductance cells.

    Each cell stores a quaternary symbol (0-3) whose conductance is defined
    by the QuatBridgeContract.  MVM applies input voltages on rows and sums
    currents along columns via KCL.
    """

    rows: int
    cols: int
    contract: QuatBridgeContract = field(default_factory=QuatBridgeContract.default)
    v_ref: float = 1.0
    rng: random.Random = field(default_factory=random.Random)
    sigma_fraction: float = 0.0

    # internal weight storage
    _weights: list[list[int]] = field(init=False, repr=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        self._weights = [[0] * self.cols for _ in range(self.rows)]

    def set_weights(self, weights: Sequence[Sequence[int]]) -> None:
        """Program the crossbar with quaternary weight symbols."""
        rows = [list(row) for row in weights]
        if len(rows) != self.rows or any(len(r) != self.cols for r in rows):
            raise ValueError(f"Expected shape ({self.rows}, {self.cols})")
        for row in rows:
            for sym in row:
                validate_quat(sym)
        self._weights = rows

    def set_weights_from_operon(self, operon: Operon) -> None:
        """Load weights from a QuatStore operon payload (row-major)."""
        parsed = parse_promoter(operon.promoter)
        shape_a, shape_b = parsed["shape_a"], parsed["shape_b"]
        if shape_a != self.rows or shape_b != self.cols:
            raise ValueError(
                f"Operon shape ({shape_a}, {shape_b}) != crossbar ({self.rows}, {self.cols})"
            )
        if len(operon.payload) != self.rows * self.cols:
            raise ValueError("payload size mismatch")
        rows: list[list[int]] = []
        for r in range(self.rows):
            rows.append(list(operon.payload[r * self.cols : (r + 1) * self.cols]))
        self.set_weights(rows)

    def conductance_matrix(
        self,
        noisy: bool | None = None,
        *,
        sigma_fraction: float | None = None,
    ) -> np.ndarray:
        """Return M×N conductance matrix (µS), optionally with noise.

        Backward-compatible API:
        - ``conductance_matrix(noisy=False)`` forces noiseless conductances.
        - ``conductance_matrix(noisy=True)`` uses ``self.sigma_fraction``.
        - ``conductance_matrix(sigma_fraction=x)`` uses explicit sigma.

        If both are provided, ``sigma_fraction`` takes precedence.
        """
        if sigma_fraction is not None:
            sf = sigma_fraction
        elif noisy is False:
            sf = 0.0
        else:
            sf = self.sigma_fraction
        mat = np.zeros((self.rows, self.cols), dtype=np.float64)
        for r in range(self.rows):
            for c in range(self.cols):
                g = self.contract.to_conductance(self._weights[r][c])
                if sf > 0:
                    g = self.contract.add_noise(g, self.rng, sf)
                mat[r, c] = g
        return mat

    def mvm(
        self,
        input_symbols: Sequence[int],
        sigma_fraction: float | None = None,
    ) -> list[float]:
        """Matrix-vector multiply: input voltages on rows, current sums on columns.

        Input symbols are mapped to voltages via v = ((symbol + 0.5) / 4) * v_ref,
        placing each symbol at the centre of its normalised bucket:
        Q0 → 0.125, Q1 → 0.375, Q2 → 0.625, Q3 → 0.875.
        Each cell contributes I = V * G (Ohm's law).
        Column currents sum via KCL.

        Returns raw column currents (floats for physics sim).
        """
        if len(input_symbols) != self.rows:
            raise ValueError(f"Expected {self.rows} input symbols, got {len(input_symbols)}")
        for sym in input_symbols:
            validate_quat(sym)

        voltages = np.array(
            [((sym + 0.5) / 4.0) * self.v_ref for sym in input_symbols], dtype=np.float64,
        )

        g = self.conductance_matrix(sigma_fraction=sigma_fraction)

        # I_col[j] = sum_i V[i] * G[i,j]  (KCL along columns)
        currents = voltages @ g
        return currents.tolist()

    def mvm_quantized(
        self,
        input_symbols: Sequence[int],
        sigma_fraction: float | None = None,
    ) -> list[SnapResult]:
        """MVM followed by quantisation through the bridge contract.

        Column currents are normalised to the conductance range and snapped.
        """
        raw_currents = self.mvm(input_symbols, sigma_fraction=sigma_fraction)
        # Max current: all inputs at max voltage × max conductance
        max_v = (3.5 / 4.0) * self.v_ref  # Q3 voltage
        max_g = self.contract.centers[-1]
        max_current = self.rows * max_v * max_g

        results: list[SnapResult] = []
        for current in raw_currents:
            ratio = max(0.0, min(1.0, current / max_current)) if max_current > 0 else 0.0
            results.append(self.contract.snap_normalized(ratio))
        return results


# ---------------------------------------------------------------------------
# Differential pair crossbar for signed weight representation
# ---------------------------------------------------------------------------

@dataclass
class DifferentialCrossbar:
    """Pair of crossbars (pos, neg) for signed weight representation.

    Effective weight = G_pos - G_neg.  MVM output = I_pos - I_neg.
    """

    rows: int
    cols: int
    contract: QuatBridgeContract = field(default_factory=QuatBridgeContract.default)
    v_ref: float = 1.0
    rng: random.Random = field(default_factory=random.Random)
    sigma_fraction: float = 0.0

    _pos: QuatCrossbar = field(init=False, repr=False)
    _neg: QuatCrossbar = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._pos = QuatCrossbar(
            rows=self.rows, cols=self.cols, contract=self.contract,
            v_ref=self.v_ref, rng=self.rng, sigma_fraction=self.sigma_fraction,
        )
        self._neg = QuatCrossbar(
            rows=self.rows, cols=self.cols, contract=self.contract,
            v_ref=self.v_ref, rng=self.rng, sigma_fraction=self.sigma_fraction,
        )

    def set_weights(
        self,
        pos_weights: Sequence[Sequence[int]],
        neg_weights: Sequence[Sequence[int]],
    ) -> None:
        self._pos.set_weights(pos_weights)
        self._neg.set_weights(neg_weights)

    def mvm(
        self,
        input_symbols: Sequence[int],
        sigma_fraction: float | None = None,
    ) -> list[float]:
        """Differential MVM: I_out = I_pos - I_neg."""
        pos_currents = self._pos.mvm(input_symbols, sigma_fraction=sigma_fraction)
        neg_currents = self._neg.mvm(input_symbols, sigma_fraction=sigma_fraction)
        return [p - n for p, n in zip(pos_currents, neg_currents)]

    def mvm_quantized(
        self,
        input_symbols: Sequence[int],
        sigma_fraction: float | None = None,
    ) -> list[SnapResult]:
        """Differential MVM with quantisation through bridge contract."""
        raw = self.mvm(input_symbols, sigma_fraction=sigma_fraction)
        max_v = (3.5 / 4.0) * self.v_ref
        max_g = self.contract.centers[-1]
        max_diff = self.rows * max_v * max_g

        results: list[SnapResult] = []
        for diff_current in raw:
            # Map [-max_diff, +max_diff] → [0, 1]
            ratio = (diff_current / max_diff + 1.0) / 2.0 if max_diff > 0 else 0.5
            ratio = max(0.0, min(1.0, ratio))
            results.append(self.contract.snap_normalized(ratio))
        return results
