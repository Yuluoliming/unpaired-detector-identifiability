"""Integrity tests for the P1a card fork.

The committed pilot card must be exactly the pinned upstream card with the two
named efficiency edits and nothing else; the misspecification control must
differ from the pilot card in the resolution formula only.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import build_lowmass_cards as cards  # noqa: E402


def strip_header(text: str) -> str:
    lines = text.splitlines(keepends=True)
    positions = [index for index, line in enumerate(lines) if line.startswith("# ---")]
    if len(positions) < 2:
        return text
    end = positions[1]
    return "".join(lines[end + 2:])   # separator line + following blank line


class ReplaceStatementTests(unittest.TestCase):
    CARD = """\
set ExecutionPath {
  Efficiency
}

module Efficiency MuonEfficiency {
  set InputArray MuonTrackingEfficiency/muons
  set OutputArray muons

  set EfficiencyFormula { (pt <= 10.0) * (0.00) +
                          (abs(eta) <= 1.5) * (pt > 10.0) * (0.95) }
}

module MomentumSmearing MuonMomentumSmearing {
  set ResolutionFormula { (abs(eta) <= 0.5) * sqrt(0.01^2) }
}
"""

    def test_replaces_only_the_named_statement(self):
        updated = cards.replace_statement(
            self.CARD, "Efficiency", "MuonEfficiency", "EfficiencyFormula", cards.UNITY_FORMULA
        )
        self.assertIn(cards.UNITY_FORMULA, updated)
        self.assertNotIn("0.95", updated)
        self.assertIn("set ResolutionFormula { (abs(eta) <= 0.5) * sqrt(0.01^2) }", updated)
        self.assertIn("set InputArray MuonTrackingEfficiency/muons", updated)

    def test_missing_module_raises(self):
        with self.assertRaises(KeyError):
            cards.replace_statement(self.CARD, "Efficiency", "Nope", "EfficiencyFormula", "")

    def test_missing_statement_raises(self):
        with self.assertRaises(ValueError):
            cards.replace_statement(self.CARD, "Efficiency", "MuonEfficiency", "ResolutionFormula", "")


class CommittedCardIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.upstream_path = REPO_ROOT / cards.UPSTREAM_RELATIVE
        if not self.upstream_path.exists():
            self.skipTest("vendored upstream card is missing")
        self.upstream = self.upstream_path.read_text(encoding="utf-8")

    def test_pilot_card_is_upstream_plus_the_two_named_edits(self):
        expected = self.upstream
        expected = cards.replace_statement(
            expected, "Efficiency", "MuonTrackingEfficiency", "EfficiencyFormula", cards.UNITY_FORMULA
        )
        expected = cards.replace_statement(
            expected, "Efficiency", "MuonEfficiency", "EfficiencyFormula", cards.UNITY_FORMULA
        )
        pilot_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\cards") / "delphes" / "dimuon_lowmass_muononly.tcl"
        if not pilot_path.exists():
            self.skipTest("pilot card is missing")
        self.assertEqual(strip_header(pilot_path.read_text(encoding="utf-8")), expected)

    def test_misspec_card_differs_only_in_the_resolution_formula(self):
        pilot_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\cards") / "delphes" / "dimuon_lowmass_muononly.tcl"
        misspec_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\cards") / "delphes" / "dimuon_lowmass_misspec.tcl"
        if not (pilot_path.exists() and misspec_path.exists()):
            self.skipTest("cards are missing")
        pilot = strip_header(pilot_path.read_text(encoding="utf-8"))
        misspec = strip_header(misspec_path.read_text(encoding="utf-8"))
        rebuilt = cards.replace_statement(
            pilot, "MomentumSmearing", "MuonMomentumSmearing", "ResolutionFormula", cards.MISSPEC_FORMULA
        )
        self.assertEqual(misspec, rebuilt)

    def test_builder_refuses_a_mismatched_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "not_upstream.tcl"
            bad.write_text("module Efficiency MuonEfficiency {\n  set EfficiencyFormula { 0 }\n}\n", encoding="utf-8")
            argv = sys.argv
            sys.argv = [
                "build_lowmass_cards",
                "--upstream", str(bad),
                "--output-dir", tmp,
            ]
            try:
                self.assertEqual(cards.main(), 2)
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
