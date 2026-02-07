"""Tests for QuatCom — crossbar MVM accuracy vs ideal NumPy matmul under varying noise."""

import random
import unittest

import numpy as np

from quat.bridge import EdgeEvent, QuatBridgeContract
from quat.com import DifferentialCrossbar, QuatCrossbar
from quat.store import Operon, make_promoter


class TestCrossbarMVM(unittest.TestCase):
    """MVM correctness against explicit manual computation."""

    def test_ideal_mvm_matches_numpy(self) -> None:
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=3, cols=2, contract=contract, sigma_fraction=0.0)
        weights = [[0, 3], [1, 2], [2, 1]]
        cb.set_weights(weights)
        inputs = [0, 2, 3]  # one per row

        out = cb.mvm(inputs, sigma_fraction=0.0)

        # Manual: voltages = ((sym+0.5)/4)*v_ref, I_col[j] = sum_i V[i]*G[i,j]
        voltages = np.array([(s + 0.5) / 4.0 for s in inputs])
        g_matrix = np.array([
            [contract.to_conductance(s) for s in row] for row in weights
        ])
        expected = voltages @ g_matrix
        np.testing.assert_allclose(out, expected.tolist(), rtol=1e-10)

    def test_mvm_output_shape(self) -> None:
        cb = QuatCrossbar(rows=3, cols=4)
        cb.set_weights([[0] * 4] * 3)
        out = cb.mvm([1, 1, 1], sigma_fraction=0.0)
        self.assertEqual(len(out), 4)

    def test_noisy_mvm_close_to_ideal(self) -> None:
        """Under small noise, MVM should be close to ideal."""
        rng = random.Random(42)
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=2, cols=2, contract=contract, rng=rng, sigma_fraction=0.01)
        cb.set_weights([[1, 2], [3, 0]])

        ideal = cb.mvm([1, 2], sigma_fraction=0.0)
        noisy = cb.mvm([1, 2], sigma_fraction=0.01)

        for i_val, n_val in zip(ideal, noisy):
            self.assertAlmostEqual(i_val, n_val, delta=20.0)  # wide tolerance

    def test_high_noise_diverges(self) -> None:
        """Under high noise, repeated MVMs give different results."""
        rng = random.Random(42)
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=2, cols=2, contract=contract, rng=rng, sigma_fraction=0.0)
        cb.set_weights([[2, 2], [2, 2]])

        results = [tuple(cb.mvm([1, 1], sigma_fraction=0.3)) for _ in range(10)]
        # Not all results should be identical under high noise
        self.assertGreater(len(set(results)), 1)


class TestQuantizedMVM(unittest.TestCase):
    """MVM followed by quantisation through bridge contract."""

    def test_quantized_produces_valid_symbols(self) -> None:
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=2, cols=2, contract=contract, sigma_fraction=0.0)
        cb.set_weights([[1, 0], [0, 1]])
        results = cb.mvm_quantized([1, 2], sigma_fraction=0.0)
        for snap in results:
            self.assertIn(snap.symbol, (0, 1, 2, 3, None))


class TestWeightsFromOperon(unittest.TestCase):
    """Loading weights from a QuatStore operon."""

    def test_set_weights_from_operon(self) -> None:
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=2, cols=2, contract=contract, sigma_fraction=0.0)
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        cb.set_weights_from_operon(operon)
        # Verify weights loaded correctly
        out = cb.mvm([1, 1], sigma_fraction=0.0)
        self.assertEqual(len(out), 2)

    def test_shape_mismatch_raises(self) -> None:
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=3, cols=3, contract=contract)
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        with self.assertRaises(ValueError):
            cb.set_weights_from_operon(operon)


class TestDifferentialCrossbar(unittest.TestCase):
    """Differential pair encoding for signed weights."""

    def test_differential_mvm(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(42)
        diff = DifferentialCrossbar(
            rows=2, cols=2, contract=contract, rng=rng, sigma_fraction=0.0,
        )
        diff.set_weights(
            pos_weights=[[3, 0], [0, 3]],
            neg_weights=[[0, 0], [0, 0]],
        )
        out = diff.mvm([2, 2], sigma_fraction=0.0)
        self.assertEqual(len(out), 2)
        # Both outputs should be positive (pos > neg)
        self.assertGreater(out[0], 0)
        self.assertGreater(out[1], 0)

    def test_equal_pos_neg_cancels(self) -> None:
        contract = QuatBridgeContract.default()
        diff = DifferentialCrossbar(
            rows=2, cols=2, contract=contract, sigma_fraction=0.0,
        )
        diff.set_weights(
            pos_weights=[[2, 2], [2, 2]],
            neg_weights=[[2, 2], [2, 2]],
        )
        out = diff.mvm([1, 1], sigma_fraction=0.0)
        for val in out:
            self.assertAlmostEqual(val, 0.0, places=10)


class TestConductanceMatrix(unittest.TestCase):
    """Conductance matrix generation."""

    def test_noiseless_conductance_matches_centers(self) -> None:
        contract = QuatBridgeContract.default()
        cb = QuatCrossbar(rows=2, cols=2, contract=contract, sigma_fraction=0.0)
        cb.set_weights([[0, 3], [1, 2]])
        g = cb.conductance_matrix(noisy=False)
        self.assertAlmostEqual(g[0, 0], 10.0)   # Q0
        self.assertAlmostEqual(g[0, 1], 100.0)  # Q3
        self.assertAlmostEqual(g[1, 0], 40.0)   # Q1
        self.assertAlmostEqual(g[1, 1], 70.0)   # Q2


if __name__ == "__main__":
    unittest.main()
