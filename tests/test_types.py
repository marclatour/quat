import unittest

from quat.types import QuatArray, QuatWord, int_to_quat_digits, quat_digits_to_int


class TestTypes(unittest.TestCase):
    def test_roundtrip_int_to_quat_and_back(self) -> None:
        for value in (0, 1, 3, 4, 15, 16, 255, 1024):
            digits = int_to_quat_digits(value)
            self.assertEqual(quat_digits_to_int(digits), value)

    def test_quatword_from_int_roundtrip(self) -> None:
        word = QuatWord.from_int(255, width=8)
        self.assertEqual(word.width, 8)
        self.assertEqual(word.to_int(), 255)

    def test_quat_array_validates_range(self) -> None:
        q = QuatArray.from_ints([0, 1, 2, 3, 0])
        self.assertEqual(q.to_ints(), [0, 1, 2, 3, 0])


if __name__ == "__main__":
    unittest.main()
