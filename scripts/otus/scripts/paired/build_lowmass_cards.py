#!/usr/bin/env python
"""Build the P1a low-mass Delphes cards from the pinned upstream CMS card.

The upstream card is vendored under ``cards/delphes/_upstream/`` with its sha256
recorded; this script performs *named, audited* edits on it so the pilot's
detector definition is reproducible on any machine and the diff is the contract.

Two cards are produced:

``dimuon_lowmass_muononly.tcl``
    The pilot card. Relative to upstream, exactly one physical change is made:
    both muon efficiency stages (``MuonTrackingEfficiency`` and
    ``MuonEfficiency``) become **unity inside the declared envelope**
    (|eta| <= 2.4, pT > 2.0 GeV) and zero outside. Everything else - above all
    the ``MuonMomentumSmearing`` resolution formula - is upstream, byte for
    byte. Consequence: inside the envelope the response is *purely* the card's
    momentum smearing, which is an analytically known kernel, so the pilot has
    a ground truth for its diagnostics.

``dimuon_lowmass_misspec.tcl``
    The sensitivity control. Same as the pilot card except that the muon
    resolution formula is deliberately wrong: a flat 2.5% pT resolution with no
    eta and no pT dependence. The audit must *fail* the card-definition check on
    this card and *pass* it on the pilot card.

Nothing here writes to ``data/``, ``outputs/`` or any checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

UPSTREAM_SHA256 = "e363da8be306a024159b52547a80045bc48b770424fb5372ffc2ff8f1f5028c0"
UPSTREAM_RELATIVE = "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/cards/delphes/_upstream/delphes_card_CMS_condaforge_3.5.1.tcl"

ENVELOPE = {"abs_eta_max": 2.4, "pt_min_gev": 2.0, "efficiency": 1.0}
UNITY_FORMULA = "set EfficiencyFormula { (abs(eta) <= 2.4) * (pt > 2.0) * (1.0) }"
# Upstream muon resolution, quoted here only so the manifest can state it the
# way the audit computes it; the card itself is never rewritten for the pilot.
RESOLUTION_BINS = [
    {"abs_eta_min": 0.0, "abs_eta_max": 0.5, "a": 0.010, "b": 1.0e-4},
    {"abs_eta_min": 0.5, "abs_eta_max": 1.5, "a": 0.015, "b": 1.5e-4},
    {"abs_eta_min": 1.5, "abs_eta_max": 2.5, "a": 0.025, "b": 3.5e-4},
]
MISSPEC_FORMULA = (
    "set ResolutionFormula { (abs(eta) <= 2.4) * (pt > 2.0) * sqrt(0.025^2) }"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_module_block(text: str, module_type: str, module_name: str) -> tuple[int, int]:
    """Return (block_start, block_end) indices of ``module <type> <name> { ... }``."""
    match = re.search(
        rf"^module\s+{re.escape(module_type)}\s+{re.escape(module_name)}\s*\{{",
        text,
        flags=re.MULTILINE,
    )
    if match is None:
        raise KeyError(f"module {module_type} {module_name} not found")
    open_brace = text.index("{", match.start())
    depth = 0
    for index in range(open_brace, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return match.start(), index + 1
    raise ValueError(f"unbalanced braces in module {module_name}")


def replace_statement(text: str, module_type: str, module_name: str, keyword: str, replacement: str) -> str:
    """Replace one ``set <keyword> { ... }`` statement inside a module block."""
    block_start, block_end = find_module_block(text, module_type, module_name)
    block = text[block_start:block_end]
    matches = list(re.finditer(rf"^\s*set\s+{re.escape(keyword)}\s*\{{", block, flags=re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one '{keyword}' in {module_type} {module_name}, found {len(matches)}"
        )
    match = matches[0]
    value_open = block.index("{", match.start())
    depth = 0
    for offset in range(value_open, len(block)):
        if block[offset] == "{":
            depth += 1
        elif block[offset] == "}":
            depth -= 1
            if depth == 0:
                value_end = offset + 1
                break
    else:  # pragma: no cover
        raise ValueError("unbalanced statement braces")
    # keep the trailing newline of the replaced statement
    if value_end < len(block) and block[value_end] == "\n":
        value_end += 1
    return text[:block_start] + block[: match.start()] + replacement + block[value_end:] + text[block_end:]


HEADER_TEMPLATE = """# ---------------------------------------------------------------------------
# {title}
#
# Generated {stamp} by scripts/paired/build_lowmass_cards.py - do not hand-edit.
# Upstream  : {upstream} (sha256 {upstream_sha})
# This file : sha256 {own_sha}
#
# Declared envelope: |eta| <= {eta_max}, pT > {pt_min} GeV, efficiency {eff}.
# Muon momentum smearing (unchanged from upstream):
#   r(pT, eta) = sqrt(a^2 + (b*pT)^2),  (a, b) =
#     (0.010, 1.0e-4)   |eta| <= 0.5
#     (0.015, 1.5e-4)   0.5 < |eta| <= 1.5
#     (0.025, 3.5e-4)   1.5 < |eta| <= 2.5
# Changes relative to upstream:
{changes}
# ---------------------------------------------------------------------------

"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=REPO_ROOT / UPSTREAM_RELATIVE)
    parser.add_argument("--output-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\cards") / "delphes")
    args = parser.parse_args()

    upstream_path = args.upstream.expanduser().resolve()
    upstream_text = upstream_path.read_text(encoding="utf-8")
    upstream_sha = hashlib.sha256(upstream_path.read_bytes()).hexdigest()
    if upstream_sha != UPSTREAM_SHA256:
        print(f"REFUSING: upstream sha256 {upstream_sha} != pinned {UPSTREAM_SHA256}", file=sys.stderr)
        return 2

    # ---- pilot card: unity efficiency in the envelope, nothing else ----------
    pilot = upstream_text
    pilot = replace_statement(
        pilot, "Efficiency", "MuonTrackingEfficiency", "EfficiencyFormula", UNITY_FORMULA
    )
    pilot = replace_statement(
        pilot, "Efficiency", "MuonEfficiency", "EfficiencyFormula", UNITY_FORMULA
    )

    # ---- misspecification control: flat 2.5% resolution ----------------------
    misspec = replace_statement(
        pilot, "MomentumSmearing", "MuonMomentumSmearing", "ResolutionFormula", MISSPEC_FORMULA
    )

    stamp = datetime.now(timezone.utc).isoformat()
    pilot_header = HEADER_TEMPLATE.format(
        title="P1a pilot card: low-mass dimuon momentum response (muon-only, unity efficiency)",
        stamp=stamp,
        upstream=UPSTREAM_RELATIVE,
        upstream_sha=UPSTREAM_SHA256,
        own_sha="(computed after writing; see MANIFEST.json)",
        eta_max=ENVELOPE["abs_eta_max"],
        pt_min=ENVELOPE["pt_min_gev"],
        eff=ENVELOPE["efficiency"],
        changes=(
            "#  1. MuonTrackingEfficiency.EfficiencyFormula -> unity inside the envelope\n"
            "#  2. MuonEfficiency.EfficiencyFormula         -> unity inside the envelope\n"
            "# (upstream values were 0.70-0.99 tracking, and 0.00 below pT = 10 GeV)"
        ),
    )
    misspec_header = HEADER_TEMPLATE.format(
        title="P1a sensitivity control: DELIBERATELY MISSPECIFIED muon resolution",
        stamp=stamp,
        upstream=UPSTREAM_RELATIVE,
        upstream_sha=UPSTREAM_SHA256,
        own_sha="(computed after writing; see MANIFEST.json)",
        eta_max=ENVELOPE["abs_eta_max"],
        pt_min=ENVELOPE["pt_min_gev"],
        eff=ENVELOPE["efficiency"],
        changes=(
            "#  1. MuonTrackingEfficiency.EfficiencyFormula -> unity inside the envelope\n"
            "#  2. MuonEfficiency.EfficiencyFormula         -> unity inside the envelope\n"
            "#  3. MuonMomentumSmearing.ResolutionFormula   -> FLAT 2.5% (no eta, no pT term)\n"
            "#     This card is a control: it must FAIL the card-definition audit."
        ),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pilot_text = pilot_header + pilot
    misspec_text = misspec_header + misspec
    pilot_path = args.output_dir / "dimuon_lowmass_muononly.tcl"
    misspec_path = args.output_dir / "dimuon_lowmass_misspec.tcl"
    pilot_path.write_text(pilot_text, encoding="utf-8")
    misspec_path.write_text(misspec_text, encoding="utf-8")

    def statement_body(card_text: str, module_type: str, module_name: str, keyword: str) -> str:
        start, end = find_module_block(card_text, module_type, module_name)
        block = card_text[start:end]
        match = re.search(rf"^\s*set\s+{re.escape(keyword)}\s*\{{.*", block, flags=re.MULTILINE | re.DOTALL)
        return re.sub(r"\s+", " ", match.group(0).split("}")[0] + "}").strip()

    manifest = {
        "schema_version": 1,
        "created_utc": stamp,
        "upstream": {
            "path": UPSTREAM_RELATIVE,
            "sha256": UPSTREAM_SHA256,
            "lines": len(upstream_text.splitlines()),
        },
        "envelope": ENVELOPE,
        "resolution_formula_bins": RESOLUTION_BINS,
        "cards": {
            "pilot": {
                "path": str(pilot_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
                "text_sha256": sha256_text(pilot_text),
                "changes": ["MuonTrackingEfficiency -> unity", "MuonEfficiency -> unity"],
                "declared_response": "lognormal, s^2 = log(1 + r(pT, eta)^2), direction and mass preserved",
                "muon_tracking_efficiency": statement_body(pilot_text, "Efficiency", "MuonTrackingEfficiency", "EfficiencyFormula"),
                "muon_efficiency": statement_body(pilot_text, "Efficiency", "MuonEfficiency", "EfficiencyFormula"),
                "muon_resolution": statement_body(pilot_text, "MomentumSmearing", "MuonMomentumSmearing", "ResolutionFormula"),
            },
            "misspec": {
                "path": str(misspec_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": hashlib.sha256(misspec_path.read_bytes()).hexdigest(),
                "changes": ["MuonTrackingEfficiency -> unity", "MuonEfficiency -> unity", "ResolutionFormula -> flat 2.5%"],
                "muon_resolution": statement_body(misspec_text, "MomentumSmearing", "MuonMomentumSmearing", "ResolutionFormula"),
            },
        },
    }
    manifest_path = args.output_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"upstream sha256 verified: {UPSTREAM_SHA256}")
    print(f"pilot   : {pilot_path.name} sha256 {manifest['cards']['pilot']['sha256'][:16]}")
    print(f"misspec : {misspec_path.name} sha256 {manifest['cards']['misspec']['sha256'][:16]}")
    print(f"manifest: {manifest_path}")
    print(f"pilot efficiency : {manifest['cards']['pilot']['muon_efficiency']}")
    print(f"pilot resolution : {manifest['cards']['pilot']['muon_resolution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
