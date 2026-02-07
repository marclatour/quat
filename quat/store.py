"""QuatStore — 32-quat promoter header v0.1, operon format, checksums.

QuatCell:   single memristive cell with programmed state + noise/drift model.
QuatMemory: addressable array of QuatCells, operon-aware layout.

All reads/writes go through QuatBridge snap logic — no binary escape hatches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Iterable, Sequence

from .bridge import EdgeEvent, QuatBridgeContract, SnapResult
from .types import int_to_quat_digits, quat_digits_to_int, validate_quat

PROMOTER_LENGTH = 32
TERMINATOR_LENGTH = 4
TERM_MAGIC = 2


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _as_quat_tuple(values: Iterable[int]) -> tuple[int, ...]:
    return tuple(validate_quat(int(value)) for value in values)


def _u8_to_quats(value: int, width: int) -> tuple[int, ...]:
    if value < 0 or value >= 4 ** width:
        raise ValueError(f"value {value} out of range for {width} quats")
    return int_to_quat_digits(value, width=width)


def _weighted_checksum(quats: tuple[int, ...], width: int = 3) -> tuple[int, ...]:
    """Weighted checksum in base-4."""
    modulus = 4 ** width
    total = 0
    for idx, digit in enumerate(quats):
        total = (total + (idx + 1) * digit) % modulus
    return int_to_quat_digits(total, width=width)


# ---------------------------------------------------------------------------
# Promoter / Terminator
# ---------------------------------------------------------------------------

def promoter_crc(promoter_prefix_30: tuple[int, ...]) -> int:
    if len(promoter_prefix_30) != 30:
        raise ValueError("promoter_prefix_30 must contain 30 quats")
    return sum(promoter_prefix_30) % 4


def make_promoter(
    *,
    role: int,
    payload_len: int,
    shape_a: int,
    shape_b: int,
    symbol_contract_id: int = 1,
    noise_contract_id: int = 1,
    target_q: int = 0,
    update_rule: int = 0,
    residency_hint: int = 0,
    addr_genome: int = 0,
    addr_group: int = 0,
    dtype: int = 0,
    version: int = 1,
    flags: int = 0,
) -> tuple[int, ...]:
    """Create a 32-quat promoter header for QuatStore v0.1."""
    prefix = (
        3,             # P[0]  MAGIC0
        1,             # P[1]  MAGIC1
        validate_quat(version),   # P[2]
        validate_quat(role),      # P[3]
        validate_quat(dtype),     # P[4]
        *_u8_to_quats(payload_len, width=2),      # P[5..6]
        *_u8_to_quats(shape_a, width=2),           # P[7..8]
        *_u8_to_quats(shape_b, width=2),           # P[9..10]
        *_u8_to_quats(symbol_contract_id, width=4),  # P[11..14]
        *_u8_to_quats(noise_contract_id, width=4),   # P[15..18]
        validate_quat(target_q),     # P[19]
        validate_quat(update_rule),  # P[20]
        validate_quat(residency_hint),  # P[21]
        *_u8_to_quats(addr_genome, width=4),  # P[22..25]
        *_u8_to_quats(addr_group, width=4),   # P[26..29]
    )
    if len(prefix) != 30:
        raise AssertionError("internal promoter prefix size mismatch")
    crc = promoter_crc(prefix)
    promoter = prefix + (crc, validate_quat(flags))
    if len(promoter) != PROMOTER_LENGTH:
        raise AssertionError("internal promoter size mismatch")
    return promoter


def parse_promoter(promoter: tuple[int, ...]) -> dict[str, int]:
    if len(promoter) != PROMOTER_LENGTH:
        raise ValueError("invalid promoter length")
    _as_quat_tuple(promoter)
    if promoter[0] != 3 or promoter[1] != 1:
        raise ValueError("invalid promoter magic")
    if promoter_crc(promoter[:30]) != promoter[30]:
        raise ValueError("invalid promoter crc")

    return {
        "version": promoter[2],
        "role": promoter[3],
        "dtype": promoter[4],
        "payload_len": quat_digits_to_int(promoter[5:7]),
        "shape_a": quat_digits_to_int(promoter[7:9]),
        "shape_b": quat_digits_to_int(promoter[9:11]),
        "symbol_contract_id": quat_digits_to_int(promoter[11:15]),
        "noise_contract_id": quat_digits_to_int(promoter[15:19]),
        "target_q": promoter[19],
        "update_rule": promoter[20],
        "residency_hint": promoter[21],
        "addr_genome": quat_digits_to_int(promoter[22:26]),
        "addr_group": quat_digits_to_int(promoter[26:30]),
        "flags": promoter[31],
    }


def make_terminator(payload: tuple[int, ...]) -> tuple[int, int, int, int]:
    payload_quats = _as_quat_tuple(payload)
    return (*_weighted_checksum(payload_quats, width=3), TERM_MAGIC)


def verify_terminator(payload: tuple[int, ...], terminator: tuple[int, ...]) -> bool:
    if len(terminator) != TERMINATOR_LENGTH:
        return False
    try:
        term_q = _as_quat_tuple(terminator)
    except ValueError:
        return False
    return term_q == make_terminator(payload)


# ---------------------------------------------------------------------------
# Operon
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Operon:
    """Single quaternary operon: promoter + payload + terminator."""

    promoter: tuple[int, ...]
    payload: tuple[int, ...]
    terminator: tuple[int, ...]

    @classmethod
    def create(cls, promoter: tuple[int, ...], payload: tuple[int, ...]) -> Operon:
        payload_q = _as_quat_tuple(payload)
        return cls(
            promoter=_as_quat_tuple(promoter),
            payload=payload_q,
            terminator=make_terminator(payload_q),
        )

    def verify(self) -> bool:
        try:
            parsed = parse_promoter(self.promoter)
        except ValueError:
            return False
        if len(self.payload) != parsed["payload_len"]:
            return False
        return verify_terminator(self.payload, self.terminator)


# ---------------------------------------------------------------------------
# QuatCell — single memristive storage element
# ---------------------------------------------------------------------------

@dataclass
class QuatCell:
    """Single memristive cell storing one quaternary symbol as conductance.

    Programmed state is a conductance value (µS).  Reads go through the bridge
    snap logic, injecting noise and drift transparently.
    """

    _conductance: float = 0.0
    _programmed_symbol: int = 0

    def program(self, symbol: int, contract: QuatBridgeContract) -> None:
        """Write a quaternary symbol into this cell (sets nominal conductance)."""
        self._programmed_symbol = validate_quat(symbol)
        self._conductance = contract.to_conductance(symbol)

    def read(
        self,
        contract: QuatBridgeContract,
        rng: random.Random,
        sigma_fraction: float = 0.05,
    ) -> SnapResult:
        """Read the cell through the bridge noise + snap pipeline."""
        noisy = contract.add_noise(self._conductance, rng=rng, sigma_fraction=sigma_fraction)
        return contract.snap(noisy)

    def apply_drift(
        self,
        contract: QuatBridgeContract,
        rng: random.Random,
        drift_rate: float = 0.0,
        elapsed: float = 1.0,
    ) -> None:
        """Simulate conductance drift over time."""
        self._conductance = contract.add_drift(
            self._conductance, rng=rng, drift_rate=drift_rate, elapsed=elapsed,
        )

    @property
    def raw_conductance(self) -> float:
        return self._conductance

    @property
    def programmed_symbol(self) -> int:
        return self._programmed_symbol


# ---------------------------------------------------------------------------
# QuatMemory — addressable array of QuatCells
# ---------------------------------------------------------------------------

@dataclass
class QuatMemory:
    """Addressable array of QuatCells with operon-aware layout.

    All reads/writes go through the QuatBridge contract.
    """

    size: int
    contract: QuatBridgeContract = field(default_factory=QuatBridgeContract.default)
    rng: random.Random = field(default_factory=random.Random)
    sigma_fraction: float = 0.05
    _cells: list[QuatCell] = field(init=False, repr=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("size must be positive")
        self._cells = [QuatCell() for _ in range(self.size)]

    def _check_address(self, address: int) -> None:
        if address < 0 or address >= self.size:
            raise IndexError(f"address {address} out of range [0, {self.size})")

    def program(self, address: int, symbol: int) -> None:
        """Write a single quaternary symbol at *address*."""
        self._check_address(address)
        self._cells[address].program(symbol, self.contract)

    def read(self, address: int) -> SnapResult:
        """Read a single cell through the bridge snap pipeline."""
        self._check_address(address)
        return self._cells[address].read(self.contract, self.rng, self.sigma_fraction)

    def program_block(self, start: int, symbols: Sequence[int]) -> None:
        """Program a contiguous block of cells."""
        if start < 0 or start + len(symbols) > self.size:
            raise IndexError(
                f"block [{start}, {start + len(symbols)}) out of range [0, {self.size})"
            )
        for offset, sym in enumerate(symbols):
            self._cells[start + offset].program(sym, self.contract)

    def read_block(self, start: int, length: int) -> list[SnapResult]:
        """Read a contiguous block of cells."""
        if start < 0 or start + length > self.size:
            raise IndexError(
                f"block [{start}, {start + length}) out of range [0, {self.size})"
            )
        return [self._cells[start + i].read(self.contract, self.rng, self.sigma_fraction)
                for i in range(length)]

    def apply_drift(self, drift_rate: float = 0.0, elapsed: float = 1.0) -> None:
        """Apply drift to every cell in the memory."""
        for cell in self._cells:
            cell.apply_drift(self.contract, self.rng, drift_rate, elapsed)

    def write_operon(self, start: int, operon: Operon) -> bool:
        """Write a full operon (promoter+payload+terminator) starting at *start*."""
        if not operon.verify():
            return False
        flat = operon.promoter + operon.payload + operon.terminator
        if start < 0 or start + len(flat) > self.size:
            return False
        self.program_block(start, flat)
        return True

    def read_operon(self, start: int) -> Operon | None:
        """Read an operon from memory at *start*, re-snapping through bridge.

        Returns None if the address is out of range or the operon is invalid.
        """
        if start < 0:
            return None

        try:
            promoter_snaps = self.read_block(start, PROMOTER_LENGTH)
        except IndexError:
            return None
        promoter_syms: list[int] = []
        for snap in promoter_snaps:
            if snap.symbol is None:
                return None
            promoter_syms.append(snap.symbol)
        promoter = tuple(promoter_syms)

        try:
            parsed = parse_promoter(promoter)
        except ValueError:
            return None

        payload_len = parsed["payload_len"]
        payload_start = start + PROMOTER_LENGTH
        try:
            payload_snaps = self.read_block(payload_start, payload_len)
        except IndexError:
            return None
        payload_syms: list[int] = []
        for snap in payload_snaps:
            if snap.symbol is None:
                return None
            payload_syms.append(snap.symbol)
        payload = tuple(payload_syms)

        term_start = payload_start + payload_len
        try:
            term_snaps = self.read_block(term_start, TERMINATOR_LENGTH)
        except IndexError:
            return None
        term_syms: list[int] = []
        for snap in term_snaps:
            if snap.symbol is None:
                return None
            term_syms.append(snap.symbol)
        terminator = tuple(term_syms)

        operon = Operon(promoter=promoter, payload=payload, terminator=terminator)
        return operon if operon.verify() else None


# ---------------------------------------------------------------------------
# QuatStore — high-level operon store (indexed by genome id)
# ---------------------------------------------------------------------------

class QuatStore:
    """In-memory quaternary operon store indexed by quaternary genome id."""

    def __init__(self) -> None:
        self._storage: dict[tuple[int, ...], list[Operon]] = {}

    def write_operon(self, genome_id: tuple[int, ...], operon: Operon) -> bool:
        key = _as_quat_tuple(genome_id)
        if not operon.verify():
            return False
        self._storage.setdefault(key, []).append(operon)
        return True

    def read_operon(self, genome_id: tuple[int, ...], index: int = -1) -> Operon | None:
        key = _as_quat_tuple(genome_id)
        candidates = self._storage.get(key)
        if not candidates:
            return None
        try:
            operon = candidates[index]
        except IndexError:
            return None
        return operon if operon.verify() else None
