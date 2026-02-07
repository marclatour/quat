"""Tests for QuatBridge — snap correctness, guard band edge cases, contract violation."""

import random
import unittest

from quat.bridge import (
    EdgeEvent,
    QuatBridgeContract,
    SnapResult,
    SymbolSpec,
    read_with_noise,
)


class TestSnapCorrectness(unittest.TestCase):
    """Nominal conductance centers snap to the correct symbol."""

    def setUp(self) -> None:
        self.contract = QuatBridgeContract.default()

    def test_exact_centers_snap_safe(self) -> None:
        for sym in range(4):
            g = self.contract.to_conductance(sym)
            result = self.contract.snap(g)
            self.assertEqual(result.symbol, sym)
            self.assertEqual(result.event, EdgeEvent.SAFE_INTERIOR)

    def test_snap_near_center_safe(self) -> None:
        """Values well inside a window snap with SAFE_INTERIOR."""
        result = self.contract.snap(42.0)  # near Q1 center 40
        self.assertEqual(result.symbol, 1)
        self.assertEqual(result.event, EdgeEvent.SAFE_INTERIOR)

    def test_all_four_windows(self) -> None:
        test_cases = [
            (10.0, 0), (40.0, 1), (70.0, 2), (100.0, 3),
        ]
        for g, expected_sym in test_cases:
            with self.subTest(g=g):
                result = self.contract.snap(g)
                self.assertEqual(result.symbol, expected_sym)


class TestGuardBandEdgeCases(unittest.TestCase):
    """Values near window edges trigger HELIX_PULSE (guard band)."""

    def setUp(self) -> None:
        self.contract = QuatBridgeContract.default()
        # guard_band_abs = 0.05 * 90 = 4.5 µS

    def test_near_low_edge_helix(self) -> None:
        # Q1 window = [30, 50], guard = 4.5 → [30, 34.5] is guard zone
        result = self.contract.snap(31.0)
        self.assertEqual(result.symbol, 1)
        self.assertEqual(result.event, EdgeEvent.HELIX_PULSE)

    def test_near_high_edge_helix(self) -> None:
        # Q2 window = [60, 80], guard = 4.5 → [75.5, 80] is guard zone
        result = self.contract.snap(79.0)
        self.assertEqual(result.symbol, 2)
        self.assertEqual(result.event, EdgeEvent.HELIX_PULSE)

    def test_exactly_at_boundary(self) -> None:
        # At the low edge of Q0 window (5.0)
        result = self.contract.snap(5.0)
        self.assertEqual(result.symbol, 0)
        self.assertEqual(result.event, EdgeEvent.HELIX_PULSE)

    def test_just_inside_safe_zone(self) -> None:
        # Q1 center=40, guard=4.5 → safe zone is (34.5, 45.5)
        result = self.contract.snap(38.0)
        self.assertEqual(result.symbol, 1)
        self.assertEqual(result.event, EdgeEvent.SAFE_INTERIOR)


class TestContractViolation(unittest.TestCase):
    """Values outside all windows are CONTRACT_VIOLATION."""

    def setUp(self) -> None:
        self.contract = QuatBridgeContract.default()

    def test_below_all_windows(self) -> None:
        result = self.contract.snap(3.0)
        self.assertIsNone(result.symbol)
        self.assertEqual(result.event, EdgeEvent.CONTRACT_VIOLATION)

    def test_above_all_windows(self) -> None:
        result = self.contract.snap(115.0)
        self.assertIsNone(result.symbol)
        self.assertEqual(result.event, EdgeEvent.CONTRACT_VIOLATION)

    def test_between_windows(self) -> None:
        # Between Q0 [5,15] and Q1 [30,50] → 22 is outside both
        result = self.contract.snap(22.0)
        self.assertIsNone(result.symbol)
        self.assertEqual(result.event, EdgeEvent.CONTRACT_VIOLATION)


class TestNormalizedSnap(unittest.TestCase):
    """Normalized [0,1] snap tests."""

    def setUp(self) -> None:
        self.contract = QuatBridgeContract.default()

    def test_centers_normalized(self) -> None:
        for sym, val in [(0, 0.125), (1, 0.375), (2, 0.625), (3, 0.875)]:
            result = self.contract.snap_normalized(val)
            self.assertEqual(result.symbol, sym)
            self.assertEqual(result.event, EdgeEvent.SAFE_INTERIOR)

    def test_boundary_triggers_helix(self) -> None:
        # At boundary 0.25, within guard_fraction=0.05
        result = self.contract.snap_normalized(0.26)
        self.assertEqual(result.event, EdgeEvent.HELIX_PULSE)

    def test_out_of_range_violation(self) -> None:
        result = self.contract.snap_normalized(-0.1)
        self.assertEqual(result.event, EdgeEvent.CONTRACT_VIOLATION)
        result = self.contract.snap_normalized(1.1)
        self.assertEqual(result.event, EdgeEvent.CONTRACT_VIOLATION)


class TestReadWithNoise(unittest.TestCase):
    """read_with_noise: noise + snap pipeline."""

    def test_low_noise_preserves_symbol(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(42)
        successes = 0
        for _ in range(100):
            g = contract.to_conductance(2)
            result = read_with_noise(g, contract, rng, sigma_fraction=0.01)
            if result.symbol == 2:
                successes += 1
        # Very low noise should preserve the symbol almost always
        self.assertGreater(successes, 95)

    def test_zero_noise_exact(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(0)
        for sym in range(4):
            g = contract.to_conductance(sym)
            result = read_with_noise(g, contract, rng, sigma_fraction=0.0)
            self.assertEqual(result.symbol, sym)


class TestNoiseModel(unittest.TestCase):
    """Gaussian + drift noise model."""

    def test_add_noise_sigma_zero_is_identity(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(1)
        val = 50.0
        result = contract.add_noise(val, rng, sigma_fraction=0.0)
        self.assertEqual(result, val)

    def test_add_noise_negative_sigma_raises(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(1)
        with self.assertRaises(ValueError):
            contract.add_noise(50.0, rng, sigma_fraction=-0.1)

    def test_add_drift_moves_value(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(42)
        val = 50.0
        drifted = contract.add_drift(val, rng, drift_rate=1.0, elapsed=10.0)
        self.assertNotEqual(drifted, val)


if __name__ == "__main__":
    unittest.main()
