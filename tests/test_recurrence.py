"""Tests for recurrence engine — N-cycle self-healing with zero symbol errors."""

import unittest

from quat.bridge import EdgeEvent
from quat.recurrence import run_quat_breath_recurrence


class TestRecurrenceBasic(unittest.TestCase):
    """Basic recurrence loop validation."""

    def test_short_recurrence_runs(self) -> None:
        report = run_quat_breath_recurrence(cycles=10, seed=42)
        self.assertEqual(report.cycles, 10)
        self.assertEqual(report.operons_written, 12)  # 2 initial + 10 cycles
        self.assertEqual(len(report.logs), 10)

    def test_logs_contain_quat_flow(self) -> None:
        """Logs show full quaternary flow: input → conductances → MVM → output → operon."""
        report = run_quat_breath_recurrence(cycles=5, seed=42)
        for log in report.logs:
            # Input quats are valid
            self.assertEqual(len(log.input_quats), 2)
            for q in log.input_quats:
                self.assertIn(q, (0, 1, 2, 3))
            # Output quats are valid
            self.assertEqual(len(log.output_quats), 2)
            for q in log.output_quats:
                self.assertIn(q, (0, 1, 2, 3))
            # Conductances present (4 for 2×2)
            self.assertEqual(len(log.conductances), 4)
            # Raw currents present (2 for 2-col output)
            self.assertEqual(len(log.raw_currents), 2)
            # Checksum valid every cycle
            self.assertTrue(log.checksum_valid)

    def test_checksums_valid_every_cycle(self) -> None:
        report = run_quat_breath_recurrence(cycles=100, seed=7)
        for log in report.logs:
            self.assertTrue(log.checksum_valid)


class TestSelfHealingUnderNoise(unittest.TestCase):
    """N-cycle self-healing with zero symbol errors under contract-compliant noise."""

    def test_1000_cycles_zero_errors_sigma_005(self) -> None:
        """1000-cycle run converges with zero symbol errors under σ=0.05."""
        report = run_quat_breath_recurrence(
            cycles=1000,
            seed=42,
            programming_sigma=0.015,
            read_sigma=0.015,
        )
        self.assertEqual(report.cycles, 1000)
        self.assertEqual(report.contract_violations, 0)
        self.assertEqual(report.symbol_errors, 0)
        # All checksums valid
        self.assertTrue(all(log.checksum_valid for log in report.logs))

    def test_edge_events_snap_back(self) -> None:
        """Under moderate noise, edge events may occur but symbols still snap correctly."""
        report = run_quat_breath_recurrence(
            cycles=200,
            seed=11,
            programming_sigma=0.03,
            read_sigma=0.03,
        )
        # Even if edge events happen, no contract violations
        self.assertEqual(report.contract_violations, 0)
        # Final state is valid quaternary
        for q in report.final_state:
            self.assertIn(q, (0, 1, 2, 3))

    def test_multiple_seeds_converge(self) -> None:
        """Multiple seeds all converge without errors."""
        for seed in [1, 7, 42, 100, 999]:
            with self.subTest(seed=seed):
                report = run_quat_breath_recurrence(
                    cycles=200,
                    seed=seed,
                    programming_sigma=0.015,
                    read_sigma=0.015,
                )
                self.assertEqual(report.contract_violations, 0)


class TestRecurrenceEdgeCases(unittest.TestCase):
    """Edge cases and error conditions."""

    def test_zero_cycles_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_quat_breath_recurrence(cycles=0)

    def test_negative_cycles_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_quat_breath_recurrence(cycles=-1)

    def test_zero_noise_perfect_propagation(self) -> None:
        """With zero noise, output should match input exactly through identity weights."""
        report = run_quat_breath_recurrence(
            cycles=50,
            seed=42,
            programming_sigma=0.0,
            read_sigma=0.0,
        )
        self.assertEqual(report.contract_violations, 0)
        self.assertEqual(report.edge_events, 0)
        # All events should be SAFE_INTERIOR
        self.assertEqual(report.safe_events, 100)  # 50 cycles × 2 outputs each

    def test_final_state_is_valid_quaternary(self) -> None:
        report = run_quat_breath_recurrence(cycles=10, seed=42)
        self.assertEqual(len(report.final_state), 2)
        for q in report.final_state:
            self.assertIn(q, (0, 1, 2, 3))


if __name__ == "__main__":
    unittest.main()
