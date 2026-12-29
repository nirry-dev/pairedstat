"""Golden-vector tests for SplitMix64 PRNG matching Study 01."""

from __future__ import annotations

import unittest

from pairedstat.rng import DEFAULT_BOOTSTRAP_SEED, MASK64, SplitMix64


class TestSplitMix64(unittest.TestCase):
    def test_study01_golden_vectors(self) -> None:
        rng = SplitMix64(DEFAULT_BOOTSTRAP_SEED)
        u64 = [hex(rng.next_u64()) for _ in range(5)]
        self.assertEqual(
            u64,
            [
                "0x9d9d7ec630c877a7",
                "0x4fc4e0577fe21a03",
                "0xdea06e8abe23980b",
                "0xcd3ca823765cc487",
                "0xcd8b25e74c42e081",
            ],
        )
        ints_15 = [rng.next_int(15) for _ in range(10)]
        self.assertEqual(ints_15, [2, 10, 9, 11, 3, 11, 13, 9, 9, 6])
        ints_17 = [rng.next_int(17) for _ in range(10)]
        self.assertEqual(ints_17, [4, 6, 5, 8, 2, 5, 1, 12, 2, 7])

    def test_seed_masked_to_64_bits(self) -> None:
        r1 = SplitMix64(42)
        r2 = SplitMix64(42 + (1 << 64))
        self.assertEqual([r1.next_u64() for _ in range(4)], [r2.next_u64() for _ in range(4)])

    def test_next_int_bounds_and_validation(self) -> None:
        rng = SplitMix64(0)
        for _ in range(50):
            val = rng.next_int(1)
            self.assertEqual(val, 0)
        with self.assertRaises(ValueError):
            rng.next_int(0)
        with self.assertRaises(ValueError):
            rng.next_int(-5)

    def test_u64_range(self) -> None:
        rng = SplitMix64(0xFFFF_FFFF_FFFF_FFFF)
        for _ in range(20):
            val = rng.next_u64()
            self.assertGreaterEqual(val, 0)
            self.assertLessEqual(val, MASK64)


if __name__ == "__main__":
    unittest.main()
