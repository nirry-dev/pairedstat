"""Deterministic 64-bit SplitMix64 PRNG with exact Lemire rejection sampling.

Matches ``Study01SplitMix64`` / ``study01_cleanroom_analysis.py`` bit-for-bit so
bootstrap intervals and permutation indices are reproducible across Python
versions and platforms without NumPy or platform-dependent RNG state.
"""

from __future__ import annotations

MASK64: int = (1 << 64) - 1
DEFAULT_BOOTSTRAP_SEED: int = 0x5101_2026_1223_0002

__all__ = ["SplitMix64", "MASK64", "DEFAULT_BOOTSTRAP_SEED"]


class SplitMix64:
    """Bit-exact SplitMix64 PRNG using Lemire's unbiased bounded sampling."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        """Advance the state and return the next unsigned 64-bit integer."""
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_int(self, upper_bound: int) -> int:
        """Return a uniformly distributed integer in ``[0, upper_bound)``."""
        if upper_bound <= 0:
            raise ValueError("upper_bound must be > 0")
        bound = upper_bound & MASK64
        threshold = ((-bound) & MASK64) % bound
        while True:
            r = self.next_u64()
            prod = r * bound
            low = prod & MASK64
            if low >= threshold:
                return int((prod >> 64) & MASK64)
