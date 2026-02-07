"""QuatBridge — Symbol contract, guard bands, snap logic, noise model.

Conductance-based quaternary symbol mapping with explicit boundary handling.
All analog-to-symbol transitions go through this contract — no binary escape hatches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple
import random


class EdgeEvent(str, Enum):
    """Outcome of mapping a noisy analog value back to a quaternary symbol."""

    SAFE_INTERIOR = "safe_interior"
    HELIX_PULSE = "helix_pulse"
    CONTRACT_VIOLATION = "contract_violation"


# Keep legacy alias so existing imports don't break.
BoundaryEvent = EdgeEvent


class SnapResult(NamedTuple):
    """Result of the single-step quantization handshake."""

    symbol: int | None
    event: EdgeEvent


@dataclass(frozen=True)
class SymbolSpec:
    """Conductance window for a single quaternary symbol."""

    center: float  # µS
    lo: float
    hi: float


# ---------------------------------------------------------------------------
# Default conductance symbol table (µS)
# ---------------------------------------------------------------------------
DEFAULT_SYMBOL_SPECS: tuple[SymbolSpec, ...] = (
    SymbolSpec(center=10.0, lo=5.0, hi=15.0),
    SymbolSpec(center=40.0, lo=30.0, hi=50.0),
    SymbolSpec(center=70.0, lo=60.0, hi=80.0),
    SymbolSpec(center=100.0, lo=90.0, hi=110.0),
)

# Guard-band width as fraction of full conductance span (5 % "Garage Tolerance")
DEFAULT_GUARD_FRACTION: float = 0.05


def _validate_quat(value: int) -> int:
    if value not in (0, 1, 2, 3):
        raise ValueError(f"Expected quaternary digit in [0, 3], got {value}")
    return value


@dataclass(frozen=True)
class QuatBridgeContract:
    """Symbol contract for quaternary conductance values.

    Two parallel mappings:
      1. Conductance (µS) — physical device readback
      2. Normalised unit interval [0, 1] — used inside crossbar MVM pipeline

    Guard bands sit at ±delta_g around each boundary.  Values landing in a
    guard band trigger a HELIX_PULSE (corrective snap).  Values outside every
    window are CONTRACT_VIOLATION.
    """

    symbols: tuple[SymbolSpec, ...] = DEFAULT_SYMBOL_SPECS
    guard_fraction: float = DEFAULT_GUARD_FRACTION

    # --- derived helpers (cached after first access) ---
    _norm_boundaries: tuple[float, ...] = field(init=False, repr=False, default=())

    def __post_init__(self) -> None:
        if len(self.symbols) != 4:
            raise ValueError("Exactly 4 symbol specs required")
        # normalised boundaries: Q0 [0.00, 0.25], Q1 (0.25, 0.50], ...
        object.__setattr__(self, "_norm_boundaries", (0.25, 0.50, 0.75))

    # -- conductance helpers ------------------------------------------------

    @property
    def centers(self) -> tuple[float, float, float, float]:
        return (
            self.symbols[0].center,
            self.symbols[1].center,
            self.symbols[2].center,
            self.symbols[3].center,
        )

    @property
    def windows(
        self,
    ) -> tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]:
        return (
            (self.symbols[0].lo, self.symbols[0].hi),
            (self.symbols[1].lo, self.symbols[1].hi),
            (self.symbols[2].lo, self.symbols[2].hi),
            (self.symbols[3].lo, self.symbols[3].hi),
        )

    @property
    def conductance_span(self) -> float:
        return self.symbols[-1].center - self.symbols[0].center

    @property
    def guard_band_abs(self) -> float:
        """Absolute guard-band width in µS (each side of a boundary)."""
        return self.guard_fraction * self.conductance_span

    @classmethod
    def default(cls) -> QuatBridgeContract:
        return cls()

    # -- conductance → symbol -----------------------------------------------

    def to_conductance(self, symbol: int) -> float:
        """Map a quaternary symbol to its nominal conductance center (µS)."""
        return self.symbols[_validate_quat(symbol)].center

    def snap(self, conductance: float) -> SnapResult:
        """Single-Step Quantization Handshake on a raw conductance reading.

        1. Find nearest symbol center.
        2. If conductance is inside that symbol's window:
           a. Check if it falls within guard_band_abs of a window edge →
              HELIX_PULSE (snap still succeeds).
           b. Otherwise → SAFE_INTERIOR.
        3. If outside every window → CONTRACT_VIOLATION (symbol=None).
        """
        best_symbol = min(range(4), key=lambda i: abs(self.symbols[i].center - conductance))
        spec = self.symbols[best_symbol]

        if not (spec.lo <= conductance <= spec.hi):
            return SnapResult(symbol=None, event=EdgeEvent.CONTRACT_VIOLATION)

        gb = self.guard_band_abs
        near_lo = (conductance - spec.lo) <= gb
        near_hi = (spec.hi - conductance) <= gb
        if near_lo or near_hi:
            return SnapResult(symbol=best_symbol, event=EdgeEvent.HELIX_PULSE)
        return SnapResult(symbol=best_symbol, event=EdgeEvent.SAFE_INTERIOR)

    # -- normalised unit-interval helpers ------------------------------------

    def normalize(self, conductance: float) -> float:
        """Map a conductance (µS) to the normalised [0, 1] interval."""
        lo = self.symbols[0].lo
        hi = self.symbols[-1].hi
        span = hi - lo
        if span <= 0:
            raise ValueError("degenerate conductance span")
        return max(0.0, min(1.0, (conductance - lo) / span))

    def snap_normalized(self, value: float) -> SnapResult:
        """Snap a normalised [0,1] value to a quaternary symbol.

        Boundaries at 0.25, 0.50, 0.75. Guard band = guard_fraction on each
        side of each boundary.
        """
        if value < 0.0 or value > 1.0:
            return SnapResult(symbol=None, event=EdgeEvent.CONTRACT_VIOLATION)

        # Determine symbol bucket
        if value <= 0.25:
            sym = 0
        elif value <= 0.50:
            sym = 1
        elif value <= 0.75:
            sym = 2
        else:
            sym = 3

        # Guard-band check at each internal boundary
        gf = self.guard_fraction
        for boundary in self._norm_boundaries:
            if abs(value - boundary) <= gf:
                return SnapResult(symbol=sym, event=EdgeEvent.HELIX_PULSE)
        return SnapResult(symbol=sym, event=EdgeEvent.SAFE_INTERIOR)

    # -- noise --------------------------------------------------------------

    def add_noise(
        self,
        value: float,
        rng: random.Random,
        sigma_fraction: float = 0.05,
    ) -> float:
        """Add Gaussian noise.  sigma_fraction is relative to conductance_span."""
        if sigma_fraction < 0:
            raise ValueError("sigma_fraction must be non-negative")
        if sigma_fraction == 0.0:
            return value
        sigma_abs = sigma_fraction * self.conductance_span
        return value + rng.gauss(0.0, sigma_abs)

    def add_drift(
        self,
        value: float,
        rng: random.Random,
        drift_rate: float = 0.0,
        elapsed: float = 1.0,
    ) -> float:
        """Linear drift + small random walk component."""
        return value + drift_rate * elapsed + rng.gauss(0.0, abs(drift_rate) * 0.1 * elapsed)


def read_with_noise(
    conductance: float,
    contract: QuatBridgeContract,
    rng: random.Random,
    sigma_fraction: float = 0.05,
) -> SnapResult:
    """Sense an analog conductance, add noise, and snap to quaternary.

    This is the primary read path.  Returns (symbol, EdgeEvent).
    """
    noisy = contract.add_noise(conductance, rng=rng, sigma_fraction=sigma_fraction)
    return contract.snap(noisy)
