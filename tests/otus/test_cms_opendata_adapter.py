"""Tests for the CMS Open Data adapter (P1b).

Synthetic ROOT files stand in for the real records: one written in the reduced
NanoAOD naming used by record 12353 (``Muon_*`` / ``GenPart_*``), and one in the
AOD-era naming pattern, so branch discovery is tested for both.

The end-to-end test runs the adapter's ``main()`` over the synthetic NanoAOD file
and checks that the output carries the P1a contract (shapes, status codes, split,
provenance attributes).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import cms_opendata_adapter as adapter  # noqa: E402

MU = 0.105658


def vec(pt, eta, phi):
    return [pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta),
            np.sqrt(pt * pt * np.cosh(eta) ** 2 + MU * MU)]


def nanoaod_events():
    """Six events covering every match status the adapter can emit."""
    # event 0: clean pair with explicit links
    # event 1: reco stored mu+ first, links reversed
    # event 2: only one reco muon linked
    # event 3: generator muon outside the envelope (soft)
    # event 4: two reco mu- candidates near the same generator muon, no link -> ambiguous
    # event 5: an extra reco muon inside the envelope
    mu_pt = [[40.0, 30.0], [30.0, 40.0], [40.0], [40.0, 30.0], [40.0, 41.0, 30.0], [40.0, 30.0, 12.0]]
    mu_eta = [[0.4, -0.9], [-0.9, 0.4], [0.4], [0.4, -0.9], [0.4, 0.4, -0.9], [0.4, -0.9, 0.2]]
    mu_phi = [[0.1, 2.0], [2.0, 0.1], [0.1], [0.1, 2.0], [0.1, 0.105, 2.0], [0.1, 2.0, 1.0]]
    mu_charge = [[-1, 1], [1, -1], [-1], [-1, 1], [-1, -1, 1], [-1, 1, 1]]
    mu_link = [[0, 1], [1, 0], [0, -1], [0, 1], [-1, -1, -1], [0, 1, -1]]
    gen_pt = [[40.0, 30.0], [40.0, 30.0], [40.0], [40.0, 1.5], [40.0, 30.0], [40.0, 30.0]]
    gen_eta = [[0.4, -0.9], [0.4, -0.9], [0.4], [0.4, -0.9], [0.4, -0.9], [0.4, -0.9]]
    gen_phi = [[0.1, 2.0], [0.1, 2.0], [0.1], [0.1, 2.0], [0.1, 2.0], [0.1, 2.0]]
    gen_pdg = [[13, -13], [13, -13], [13], [13, -13], [13, -13], [13, -13]]
    gen_status = [[1, 1], [1, 1], [1], [1, 1], [1, 1], [1, 1]]
    return {
        "event": np.arange(len(mu_pt), dtype=np.int64) + 1000,
        "nMuon": np.array([len(x) for x in mu_pt], dtype=np.int32),
        "Muon_pt": ak.Array(mu_pt), "Muon_eta": ak.Array(mu_eta), "Muon_phi": ak.Array(mu_phi),
        "Muon_mass": ak.Array([[MU] * len(x) for x in mu_pt]),
        "Muon_charge": ak.Array(mu_charge), "Muon_genPartIdx": ak.Array(mu_link),
        "nGenPart": np.array([len(x) for x in gen_pt], dtype=np.int32),
        "GenPart_pt": ak.Array(gen_pt), "GenPart_eta": ak.Array(gen_eta),
        "GenPart_phi": ak.Array(gen_phi), "GenPart_mass": ak.Array([[MU] * len(x) for x in gen_pt]),
        "GenPart_pdgId": ak.Array(gen_pdg), "GenPart_status": ak.Array(gen_status),
        "GenPart_charge": ak.Array([[-np.sign(p) for p in row] for row in gen_pdg]),
    }


def write_root(path: Path, events: dict) -> Path:
    with uproot.recreate(path) as handle:
        handle["Events"] = events
    return path


class ClassifyTests(unittest.TestCase):
    def test_nanoaod_naming(self):
        names = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge",
                 "Muon_genPartIdx", "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi",
                 "GenPart_mass", "GenPart_pdgId", "GenPart_status"]
        found = adapter.classify(names)
        self.assertIn("Muon", found["reco"])
        self.assertEqual(found["reco"]["Muon"]["gen_link"], "Muon_genPartIdx")
        self.assertIn("GenPart", found["gen"])
        self.assertEqual(found["gen"]["GenPart"]["pdg"], "GenPart_pdgId")

    def test_aod_era_naming(self):
        names = ["recoMuons_pt", "recoMuons_eta", "recoMuons_phi", "recoMuons_mass",
                 "recoMuons_charge", "genParticles_pt", "genParticles_eta",
                 "genParticles_phi", "genParticles_mass", "genParticles_pdgId"]
        found = adapter.classify(names)
        self.assertIn("recoMuons", found["reco"])
        self.assertIn("genParticles", found["gen"])
        self.assertIsNone(found["reco"]["recoMuons"]["gen_link"])

    def test_junk_branches_are_ignored(self):
        found = adapter.classify(["Jet_pt", "MET_pt", "run", "luminosityBlock"])
        self.assertEqual(found["reco"], {})
        self.assertEqual(found["gen"], {})


class MatchTests(unittest.TestCase):
    def setUp(self):
        events = nanoaod_events()
        self.truth, self.reco, self.status, self.extra = [], [], [], []
        links, charges, gen_pdg, gen_status = [], [], [], []
        for index in range(len(events["nMuon"])):
            vecs = adapter.four_vector_from_columns(
                events["Muon_pt"][index], events["Muon_eta"][index], events["Muon_phi"][index],
                events["Muon_mass"][index])
            self.reco.append(vecs)
            charges.append(np.asarray(events["Muon_charge"][index], dtype=float))
            links.append(np.asarray(events["Muon_genPartIdx"][index], dtype=int))
            gvecs = adapter.four_vector_from_columns(
                events["GenPart_pt"][index], events["GenPart_eta"][index], events["GenPart_phi"][index],
                events["GenPart_mass"][index])
            self.truth.append(gvecs)
            gen_pdg.append(np.asarray(events["GenPart_pdgId"][index], dtype=int))
            gen_status.append(np.asarray(events["GenPart_status"][index], dtype=int))
        self.block = adapter.build_events(self.reco, self.truth, reco_charge=charges,
                                          gen_links=links, gen_pdg=gen_pdg, gen_status=gen_status)

    def test_clean_pair_is_matched_and_charge_ordered(self):
        block = self.block
        self.assertEqual(block["match_status"][0], 0)
        self.assertEqual(block["match_status"][1], 0)
        # slot 0 must always be mu- (pdgId 13), even when reco stores mu+ first
        np.testing.assert_allclose(block["reco"][1, 0][:2], self.reco[1][1][:2], rtol=1e-9)
        np.testing.assert_allclose(block["reco"][1, 1][:2], self.reco[1][0][:2], rtol=1e-9)
        np.testing.assert_allclose(block["truth"][1, 0], self.truth[1][0], rtol=1e-9)

    def test_single_matched_muon_is_status_one(self):
        self.assertEqual(self.block["match_status"][2], 1)

    def test_generator_outside_envelope_is_status_four(self):
        self.assertEqual(self.block["match_status"][3], 4)

    def test_two_candidates_near_one_generator_muon_are_ambiguous(self):
        self.assertEqual(self.block["match_status"][4], 3)

    def test_extra_reco_muon_is_counted_not_failed(self):
        self.assertEqual(self.block["match_status"][5], 0)
        self.assertEqual(int(self.block["extra_reco_muons"][5]), 1)
        self.assertEqual(int(self.block["extra_reco_muons"][0]), 0)

    def test_duplicate_generator_copies_do_not_form_a_pair(self):
        """Reduced NanoAOD repeats one muon per history step with identical kinematics.

        Taking the first two by charge would pair a muon with its own copy and give
        a near-zero pair mass; the adapter must take the leading mu- and mu+ instead.
        """
        mu_minus = [40.0 * np.cos(0.1), 40.0 * np.sin(0.1), 40.0 * np.sinh(0.3),
                    np.sqrt(1600.0 * np.cosh(0.3) ** 2 + MU * MU)]
        mu_plus = [30.0 * np.cos(2.0), 30.0 * np.sin(2.0), 30.0 * np.sinh(-0.5),
                   np.sqrt(900.0 * np.cosh(0.5) ** 2 + MU * MU)]
        reco = [np.array([mu_minus, mu_plus])]
        # four generator entries: two copies of mu- then two copies of mu+
        gen = [np.array([mu_minus, mu_minus, mu_plus, mu_plus])]
        block = adapter.build_events(
            reco, gen,
            reco_charge=[np.array([-1.0, 1.0])],
            gen_links=[np.array([0, 2])],
            gen_pdg=[np.array([13, 13, -13, -13])],
            gen_status=[np.array([1, 1, 1, 1])],
        )
        self.assertEqual(int(block["match_status"][0]), 0)
        mass = adapter.mass_of_pair(block["truth"][0])
        self.assertGreater(mass, 50.0)          # a real resonance-like pair, not 2*mu
        # slot 0 must be the mu- (pdgId 13 -> charge -1)
        self.assertAlmostEqual(float(block["truth"][0, 0, 0]), float(mu_minus[0]), places=6)
        self.assertAlmostEqual(float(block["truth"][0, 1, 0]), float(mu_plus[0]), places=6)

    def test_delta_r_fallback_without_links(self):
        # same reco/gen content, but no link branch at all -> falls back to charge + DeltaR
        block = adapter.build_events(self.reco[:2], self.truth[:2], reco_charge=[
            np.asarray(nanoaod_events()["Muon_charge"][i], dtype=float) for i in (0, 1)],
            gen_links=None,
            gen_pdg=[np.asarray(nanoaod_events()["GenPart_pdgId"][i], dtype=int) for i in (0, 1)],
            gen_status=[np.asarray(nanoaod_events()["GenPart_status"][i], dtype=int) for i in (0, 1)])
        self.assertEqual(list(block["match_status"][:2]), [0, 0])
        np.testing.assert_allclose(block["reco"][1, 0][:2], self.reco[1][1][:2], rtol=1e-9)


class ChecksumTests(unittest.TestCase):
    def test_adler32_matches_zlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            payload = b"open data " * 1000
            path.write_bytes(payload)
            expected = f"adler32:{zlib.adler32(payload) & 0xFFFFFFFF:08x}"
            self.assertEqual(adapter.adler32_file(path), expected)


class EndToEndTests(unittest.TestCase):
    def test_probe_and_package_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = write_root(tmp_path / "nano.root", nanoaod_events())
            report = adapter.probe(source)
            self.assertIn("Events", report["trees"])
            self.assertIn("Muon", report["trees"]["Events"]["classified"]["reco"])

            output = tmp_path / "pairs.h5"
            argv = sys.argv
            sys.argv = ["cms_opendata_adapter", "--input", str(source), "--output", str(output),
                        "--sample-name", "nano"]
            try:
                self.assertEqual(adapter.main(), 0)
            finally:
                sys.argv = argv

            import h5py
            with h5py.File(output, "r") as handle:
                group = handle["nano"]
                self.assertEqual(group["truth"].shape, (6, 2, 4))
                self.assertEqual(group["reco"].shape, (6, 2, 4))
                status = group["match_status"][:]
                self.assertEqual(list(status), [0, 0, 1, 4, 3, 0])
                split = group["split"][:]
                self.assertEqual(len(split), 6)
                self.assertEqual(len(set(np.asarray(group["row_index"]))), 6)
                self.assertEqual(group.attrs["tree"], "Events")
                self.assertEqual(group.attrs["reco_prefix"], "Muon")
                self.assertEqual(group.attrs["gen_prefix"], "GenPart")


if __name__ == "__main__":
    unittest.main()
