import random
import unittest

from quat.noise import NoiseContract, NoiseModel, SymbolWindow, read_with_noise


class TestNoise(unittest.TestCase):
    def test_uniform_windows_decode_and_encode(self) -> None:
        windows = SymbolWindow.uniform(0.0, 2.8, guard_band=0.05)
        for symbol in range(4):
            voltage = windows.encode(symbol)
            self.assertEqual(windows.decode(voltage), symbol)

    def test_read_with_noise_within_contract(self) -> None:
        rng = random.Random(42)
        windows = SymbolWindow.uniform(0.0, 2.8, guard_band=0.08)
        model = NoiseModel(gaussian_sigma=0.01, drift_per_second=0.001, rng=rng)
        contract = NoiseContract(max_noise_amplitude=0.08, max_drift_per_second=0.01)
        out = read_with_noise(
            symbol=2,
            symbol_window=windows,
            noise_model=model,
            noise_contract=contract,
            elapsed_seconds=0.5,
        )
        self.assertIn(out, (1, 2, 3))

    def test_read_with_noise_violates_contract(self) -> None:
        rng = random.Random(1)
        windows = SymbolWindow.uniform(0.0, 2.8, guard_band=0.1)
        model = NoiseModel(gaussian_sigma=0.2, drift_per_second=0.0, rng=rng)
        contract = NoiseContract(max_noise_amplitude=0.01, max_drift_per_second=0.01)
        with self.assertRaises(ValueError):
            read_with_noise(1, windows, model, contract)


if __name__ == "__main__":
    unittest.main()
