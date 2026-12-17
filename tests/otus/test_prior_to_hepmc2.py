"""Round-trip test for the truth-prior -> HepMC2 writer (P1a).

The writer is only correct if the repository's own HepMC2 parser reads back the
same four-vectors, so the test converts a synthetic prior and re-parses it with
``scripts/prior_build/hepmc_to_prior_hdf5.stream_events``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "prior_build"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from hepmc_to_prior_hdf5 import stream_events  # noqa: E402
from prior_to_hepmc2 import write_hepmc2  # noqa: E402


def synthetic_events(count: int = 7, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mass = 3.096
    momentum = 1.2
    vectors = np.zeros((count, 2, 4), dtype=np.float64)
    for index in range(count):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        energy = mass / 2.0
        vectors[index, 0, :3] = momentum * direction
        vectors[index, 0, 3] = energy
        vectors[index, 1, :3] = -momentum * direction
        vectors[index, 1, 3] = energy
    return vectors


class Hepmc2RoundTripTests(unittest.TestCase):
    def test_writer_layout_is_parsed_back_by_the_repo_parser(self):
        vectors = synthetic_events()
        weights = np.linspace(1.0, 2.0, len(vectors))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.hepmc2"
            write_hepmc2(path, vectors, weights)
            text = path.read_text(encoding="ascii")
            self.assertTrue(text.startswith("HepMC::Version 2.06.09\n"))
            self.assertIn("HepMC::IO_GenEvent-START_EVENT_LISTING\n", text)
            self.assertTrue(text.endswith("HepMC::IO_GenEvent-END_EVENT_LISTING\n"))

            events = list(stream_events(path))
        self.assertEqual(len(events), len(vectors))
        for event, expected in zip(events, vectors):
            minus = event.particles[1]
            plus = event.particles[2]
            self.assertEqual(minus.pdg, 13)
            self.assertEqual(plus.pdg, -13)
            self.assertEqual(minus.status, 1)
            np.testing.assert_allclose([minus.px, minus.py, minus.pz, minus.e], expected[0], rtol=1e-12)
            np.testing.assert_allclose([plus.px, plus.py, plus.pz, plus.e], expected[1], rtol=1e-12)
        # the E-line weight is what the parser reads back
        for event, weight in zip(events, weights):
            self.assertAlmostEqual(event.weights[0], weight, places=12)

    def test_event_numbering_is_sequential_and_unique(self):
        vectors = synthetic_events(count=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.hepmc2"
            write_hepmc2(path, vectors, np.ones(len(vectors)))
            numbers = [
                int(line.split()[1])
                for line in path.read_text(encoding="ascii").splitlines()
                if line.startswith("E ")
            ]
        self.assertEqual(numbers, list(range(5)))


if __name__ == "__main__":
    unittest.main()
