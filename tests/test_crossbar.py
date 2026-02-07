import unittest

from quat.crossbar import QuatCrossbar


class TestCrossbar(unittest.TestCase):
    def test_ideal_mvm_matches_explicit_compute(self) -> None:
        crossbar = QuatCrossbar(rows=2, cols=3, conductance_levels=(1.0, 2.0, 3.0, 4.0))
        crossbar.set_weights(((0, 1, 2), (3, 2, 1)))
        x = (0, 2, 3)

        out = crossbar.mvm(x, noise_sigma=0.0)

        voltages = [symbol / 3.0 for symbol in x]
        expected = []
        for row in ((0, 1, 2), (3, 2, 1)):
            expected.append(
                sum(crossbar.conductance_levels[symbol] * v for symbol, v in zip(row, voltages))
            )
        for observed, target in zip(out, expected):
            self.assertAlmostEqual(observed, target, places=10)

    def test_noisy_mvm_shape(self) -> None:
        crossbar = QuatCrossbar(rows=4, cols=5)
        crossbar.set_weights(((0, 0, 0, 0, 0),) * 4)
        x = (1, 1, 1, 1, 1)
        out = crossbar.mvm(x, noise_sigma=1e-7)
        self.assertEqual(len(out), 4)


if __name__ == "__main__":
    unittest.main()
