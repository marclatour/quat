"""Recurrence engine: write → drift → heal → loop.

The paradigm proof — every cycle:
  1. Retrieve operon from QuatStore
  2. Compute MVM on conductances (QuatCom crossbar)
  3. Apply noise / drift
  4. Snap / heal through QuatBridge
  5. Write new operon (checksum verified)

Logs every step in quat form — no binary intermediates stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Sequence

from .bridge import EdgeEvent, QuatBridgeContract, SnapResult
from .com import QuatCrossbar
from .store import Operon, QuatStore, make_promoter, parse_promoter
from .types import validate_quat


@dataclass(frozen=True)
class CycleLog:
    """Log entry for a single recurrence cycle — all in quat form."""

    cycle: int
    input_quats: tuple[int, ...]
    conductances: tuple[float, ...]          # physics sim (float)
    raw_currents: tuple[float, ...]          # physics sim (float)
    output_quats: tuple[int, ...]
    events: tuple[EdgeEvent, ...]
    checksum_valid: bool
    flags: int


@dataclass
class RecurrenceReport:
    """Summary of a full recurrence run."""

    cycles: int
    final_state: tuple[int, ...]
    safe_events: int
    edge_events: int
    contract_violations: int
    operons_written: int
    logs: list[CycleLog] = field(default_factory=list)

    @property
    def symbol_errors(self) -> int:
        return self.contract_violations


# ---------------------------------------------------------------------------
# Normalise crossbar currents into bridge conductance domain
# ---------------------------------------------------------------------------

def _normalize_current(
    current: float,
    *,
    min_current: float,
    max_current: float,
) -> float:
    """Normalise a raw column current from [min_current, max_current] to [0, 1]."""
    span = max_current - min_current
    if span <= 0:
        raise ValueError("max_current must exceed min_current")
    return max(0.0, min(1.0, (current - min_current) / span))


# ---------------------------------------------------------------------------
# Main recurrence loop
# ---------------------------------------------------------------------------

def run_quat_breath_recurrence(
    cycles: int = 1000,
    seed: int = 7,
    programming_sigma: float = 0.015,
    read_sigma: float = 0.015,
    drift_rate: float = 0.0,
    verbose: bool = False,
) -> RecurrenceReport:
    """Minimal falsifiable recurrence loop (QuatBreathRecurrence).

    Data remains quaternary in storage and interfaces:
    - state payload is two quats
    - weight payload is four quats (2×2)
    - floats only for physics sim, never stored
    """
    if cycles <= 0:
        raise ValueError("cycles must be positive")

    rng = random.Random(seed)
    bridge = QuatBridgeContract.default()
    store = QuatStore()
    genome_id = (0, 0, 0, 0)

    # -- Store weight operon (2×2 identity-like) ----------------------------
    weight_promoter = make_promoter(
        role=1,          # WEIGHTS
        payload_len=4,
        shape_a=2,
        shape_b=2,
        symbol_contract_id=1,
        noise_contract_id=1,
        addr_genome=0,
        addr_group=1,
        residency_hint=1,  # PIN
    )
    weight_payload = (1, 0, 0, 1)
    weight_operon = Operon.create(weight_promoter, weight_payload)
    if not store.write_operon(genome_id, weight_operon):
        raise RuntimeError("failed to persist weight operon")

    # -- Store initial state operon -----------------------------------------
    state_promoter = make_promoter(
        role=3,          # STATE
        payload_len=2,
        shape_a=2,
        shape_b=0,
        symbol_contract_id=1,
        noise_contract_id=1,
        target_q=2,
        update_rule=1,   # NUDGE_TO_TARGET
        addr_genome=0,
        addr_group=2,
    )
    state_operon = Operon.create(state_promoter, (1, 2))
    if not store.write_operon(genome_id, state_operon):
        raise RuntimeError("failed to persist initial state operon")

    safe_events = 0
    edge_events = 0
    contract_violations = 0
    operons_written = 2
    logs: list[CycleLog] = []

    for cycle_idx in range(cycles):
        # 1. Retrieve operons
        weights = store.read_operon(genome_id, 0)
        state = store.read_operon(genome_id, -1)
        if weights is None or state is None:
            raise RuntimeError("store read failed")

        input_quats = state.payload

        # 2. Build crossbar and compute MVM
        crossbar = QuatCrossbar(
            rows=2,
            cols=2,
            contract=bridge,
            rng=rng,
            sigma_fraction=programming_sigma,
        )
        crossbar.set_weights_from_operon(weights)

        # Record conductances for log
        g_mat = crossbar.conductance_matrix(noisy=False)
        conductances = tuple(float(g_mat[r, c]) for r in range(2) for c in range(2))

        raw_currents_list = crossbar.mvm(input_quats, sigma_fraction=programming_sigma)

        # Current range for normalisation:
        # min = all Q0 inputs (V=0.125) × all Q0 weights (G=10µS) × nrows
        # max = all Q3 inputs (V=0.875) × all Q3 weights (G=100µS) × nrows
        min_v = (0.5 / 4.0) * crossbar.v_ref   # Q0 voltage
        max_v = (3.5 / 4.0) * crossbar.v_ref   # Q3 voltage
        min_current = crossbar.rows * min_v * bridge.centers[0]
        max_current = crossbar.rows * max_v * bridge.centers[-1]

        # 3. Apply noise/drift → snap/heal
        next_state: list[int] = []
        cycle_events: list[EdgeEvent] = []
        saw_edge = False
        saw_violation = False

        for col_idx, current in enumerate(raw_currents_list):
            # Normalise current to [0, 1]
            norm = _normalize_current(
                current, min_current=min_current, max_current=max_current,
            )
            # Read noise (applied in normalised domain)
            norm += rng.gauss(0.0, read_sigma)
            # Apply drift in normalised domain
            if drift_rate > 0:
                norm += drift_rate * rng.gauss(0.0, 0.01)
            # Clamp to physical range (current cannot be negative in single-ended crossbar)
            norm = max(0.0, min(1.0, norm))

            # 4. Snap via normalised unit-interval (heal)
            snap = bridge.snap_normalized(norm)

            if snap.event is EdgeEvent.SAFE_INTERIOR:
                safe_events += 1
            elif snap.event is EdgeEvent.HELIX_PULSE:
                edge_events += 1
                saw_edge = True
            else:
                contract_violations += 1
                saw_violation = True

            cycle_events.append(snap.event)

            if snap.symbol is not None:
                next_state.append(snap.symbol)
            else:
                # Self-healing: fall back to previous state
                next_state.append(state.payload[len(next_state)])

        # 5. Write new operon with checksum
        flags = 0
        if saw_violation:
            flags = 3   # CONTRACT_VIOLATION_SEEN
        elif saw_edge:
            flags = 1   # EDGE_EVENTS_LOGGED

        next_promoter = make_promoter(
            role=3,
            payload_len=2,
            shape_a=2,
            shape_b=0,
            symbol_contract_id=1,
            noise_contract_id=1,
            target_q=2,
            update_rule=1,
            addr_genome=0,
            addr_group=2,
            flags=flags,
        )
        next_operon = Operon.create(next_promoter, tuple(next_state))
        checksum_valid = next_operon.verify()
        if not store.write_operon(genome_id, next_operon):
            raise RuntimeError("store write failed")
        operons_written += 1

        log = CycleLog(
            cycle=cycle_idx,
            input_quats=input_quats,
            conductances=conductances,
            raw_currents=tuple(raw_currents_list),
            output_quats=tuple(next_state),
            events=tuple(cycle_events),
            checksum_valid=checksum_valid,
            flags=flags,
        )
        logs.append(log)

        if verbose:
            print(
                f"[{cycle_idx:4d}] in={input_quats} → out={tuple(next_state)} "
                f"events={[e.value for e in cycle_events]} flags={flags}"
            )

    final_operon = store.read_operon(genome_id, -1)
    if final_operon is None:
        raise RuntimeError("final state read failed")

    return RecurrenceReport(
        cycles=cycles,
        final_state=tuple(final_operon.payload),
        safe_events=safe_events,
        edge_events=edge_events,
        contract_violations=contract_violations,
        operons_written=operons_written,
        logs=logs,
    )
