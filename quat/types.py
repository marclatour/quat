"""Quaternary data types and conversion helpers."""

from __future__ import annotations

from dataclasses import dataclass


def validate_quat(value: int) -> int:
    """Return the value if it is a valid quaternary digit."""
    if value not in (0, 1, 2, 3):
        raise ValueError(f"Expected quaternary digit in [0, 3], got {value}")
    return value


def int_to_quat_digits(value: int, width: int | None = None) -> tuple[int, ...]:
    """Convert a non-negative integer to quaternary digits (MSD first)."""
    if value < 0:
        raise ValueError("value must be non-negative")

    if value == 0:
        digits: list[int] = [0]
    else:
        digits = []
        remainder = value
        while remainder:
            remainder, digit = divmod(remainder, 4)
            digits.append(digit)
        digits.reverse()

    if width is not None:
        if width <= 0:
            raise ValueError("width must be positive")
        if len(digits) > width:
            raise ValueError(f"value {value} does not fit in width {width}")
        digits = [0] * (width - len(digits)) + digits

    return tuple(digits)


def quat_digits_to_int(digits: tuple[int, ...] | list[int]) -> int:
    """Convert quaternary digits (MSD first) to an integer."""
    total = 0
    for digit in digits:
        validate_quat(digit)
        total = total * 4 + digit
    return total


@dataclass(frozen=True)
class QuatWord:
    """Fixed-width word of quaternary digits."""

    digits: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.digits:
            raise ValueError("QuatWord must contain at least one digit")
        for digit in self.digits:
            validate_quat(digit)

    @classmethod
    def from_int(cls, value: int, width: int = 8) -> "QuatWord":
        return cls(int_to_quat_digits(value, width=width))

    @property
    def width(self) -> int:
        return len(self.digits)

    def to_int(self) -> int:
        return quat_digits_to_int(self.digits)

    def __str__(self) -> str:
        return "".join(str(d) for d in self.digits)


@dataclass(frozen=True)
class QuatArray:
    """Simple array constrained to quaternary digits."""

    data: tuple[int, ...]

    def __post_init__(self) -> None:
        validated = []
        for value in self.data:
            validated.append(validate_quat(int(value)))
        object.__setattr__(self, "data", tuple(validated))

    @classmethod
    def from_ints(cls, values: list[int] | tuple[int, ...]) -> "QuatArray":
        return cls(tuple(values))

    def to_ints(self) -> list[int]:
        return list(self.data)
