"""Public import contract added during the 2026-12-11 maintenance pass."""

import unittest

from apen_event_residual import Correction, EpisodicResidualMemory, EpisodicResidualMemoryV2


class PublicApiTests(unittest.TestCase):
    def test_forward_only_class_available_from_package(self) -> None:
        memory = EpisodicResidualMemoryV2(key_dim=1, capacity=1, top_k=1)
        self.assertIsInstance(memory, EpisodicResidualMemory)
        self.assertIsInstance(
            memory.predict(key=[0.0], baseline=2.0, at_time=0), Correction
        )
        memory.observe(key=[0.0], residual=4.0, available_at=0, observed_at=0)
        with self.assertRaises(ValueError):
            memory.predict(key=[0.0], baseline=2.0, at_time=0)


if __name__ == "__main__":
    unittest.main()
