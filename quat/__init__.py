"""Core package exports for quaternary CIM simulation."""

from .bridge import (
    BoundaryEvent,
    EdgeEvent,
    QuatBridgeContract,
    SnapResult,
    SymbolSpec,
    read_with_noise,
)
from .com import DifferentialCrossbar, QuatCrossbar
from .recurrence import CycleLog, RecurrenceReport, run_quat_breath_recurrence
from .store import (
    Operon,
    QuatCell,
    QuatMemory,
    QuatStore,
    make_promoter,
    make_terminator,
    parse_promoter,
)
from .types import QuatArray, QuatWord, int_to_quat_digits, quat_digits_to_int

__all__ = [
    "int_to_quat_digits",
    "quat_digits_to_int",
    "QuatWord",
    "QuatArray",
    "SymbolSpec",
    "EdgeEvent",
    "BoundaryEvent",
    "SnapResult",
    "QuatBridgeContract",
    "read_with_noise",
    "QuatCrossbar",
    "DifferentialCrossbar",
    "Operon",
    "QuatCell",
    "QuatMemory",
    "QuatStore",
    "make_promoter",
    "make_terminator",
    "parse_promoter",
    "CycleLog",
    "RecurrenceReport",
    "run_quat_breath_recurrence",
]
