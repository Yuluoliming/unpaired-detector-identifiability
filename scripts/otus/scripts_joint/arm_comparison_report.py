"""Emit the step-1 deliverable: the arm comparison table as markdown.

Reads `arm_comparison.json`, produced by `arm_comparison_table.py`, and writes
`REPORT.md` beside it. Kept separate from the measuring script so the numbers are
generated once and the prose can be revised without re-running the GPU reads.

Run::

    python scripts_joint/arm_comparison_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "arm_comparison" / "arm_comparison.json"
OUTPUT = SOURCE.parent / "REPORT.md"
ORDER = {"ABSENT": 0, "STRUCTURED": 1, "FREE": 2}


def main() -> int:
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = report["rows"]
    lines: list[str] = []
    add = lines.append

    add("# Arm comparison table")
    add("")
    add("**artifact-measured.** Built by `scripts_joint/arm_comparison_table.py` from the")
    add("measurements that survived the 2026-10-15 audit. This is step 1 of the agreed")
    add("sequence: one table answering which model actually improved what.")
    add("")
    add("Every column states its source, so a contaminated number cannot hide among clean ones.")
    add("")
    add("| column | source | independent of the head-layout bug? |")
    add("|---|---|---|")
    add("| peak / CMS | the component-resolved 1S fit, `upsilon_component_response.json` | **yes**, it is a fit to the decoded mass |")
    add("| position | median minus the CMS fit, same file | **yes**, same reason |")
    add("| injected sigma | recomputed via `noise_layout.read_sigma` | validated against the empirical injected noise to 3 % |")
    add("| mean-map form | `config.resolved.json` of the arm | yes |")
    add("")
    add("Read at each arm's stage-1 best checkpoint where one exists. The epoch per row is")
    add("in the JSON.")
    add("")
    add("## The table")
    add("")
    add("| arm | mean map | noise | head | peak / CMS | position [MeV] | injected sigma_l |")
    add("|---|---|---|---|---|---|---|")
    for row in sorted(rows, key=lambda r: (ORDER.get(r["mean_map"], 9), r["peak_over_cms"])):
        add(
            f"| {row['arm']} | {row['mean_map']} | {row['noise_mode']} | {row['head']} | "
            f"{row['peak_over_cms']:.3f} | {row['position_mev']:+.2f} | "
            f"{row['injected_sigma']:.5f} |"
        )
    add("")
    add("## What the table establishes")
    add("")
    add("### 1. The mean-map FORM is the mass-scale axis")
    add("")
    add("| mean-map form | n | abs(position) max | abs(position) mean | peak/CMS range |")
    add("|---|---|---|---|---|")
    for form in ("ABSENT", "STRUCTURED", "FREE"):
        block = [r for r in rows if r["mean_map"] == form]
        if not block:
            continue
        positions = [abs(r["position_mev"]) for r in block]
        widths = [r["peak_over_cms"] for r in block]
        add(
            f"| {form} | {len(block)} | {max(positions):.2f} MeV | "
            f"{sum(positions) / len(positions):.2f} MeV | "
            f"{min(widths):.3f}-{max(widths):.3f} |"
        )
    add("")
    add("**The free 840k-parameter mean map is the only form that breaks the mass scale.**")
    add("The two FREE arms sit at -62.8 and -81.3 MeV; every ABSENT arm is within 6.9 MeV and")
    add("every STRUCTURED arm within 3.7 MeV. This agrees with the three-arm paired-bench table")
    add("of section 1.41 and with the 2026-10-13 diagnosis that a free mean map fitted by a")
    add("marginal objective saturates. It is now visible in the peak POSITION, not only in the")
    add("paired-bench bias.")
    add("")
    add("### 2. The width spans a factor 2.4 and does NOT sort by mean map")
    add("")
    add("peak/CMS runs from 0.729 (discriminator) to 1.718 (kernel refit) with no ordering by")
    add("mean-map form, so the width is an axis of its own. Within ABSENT, which holds the mean")
    add("map fixed, the width still spans the full 0.729-1.718.")
    add("")
    add("### 3. Only one configuration lands on the CMS width, and it is the hand calibration")
    add("")
    add("`kernel +10%` reads 1.007 with the mass scale intact (+4.01 MeV): the only arm correct")
    add("on both axes. **Its limitation is methodological, not numerical.** The 1.10 factor was")
    add("chosen as the value best satisfying the J/psi, Z *and* Upsilon targets (section 1.72-G),")
    add("so the agreement is post-unblinding and must be labelled so.")
    add("")
    add("### 4. The 180-epoch schedule does not close the width gap")
    add("")
    add("`Std180` 0.782 and `Struct180` 0.817 sit alongside the stage-1-only `kneeAmpTrain` 0.782")
    add("and `MEANOFF` 0.906. Running all three stages does not by itself deliver the width,")
    add("consistent with section 1.66: the tail multiplier can move the peak by at most 2.1 %.")
    add("")
    add("### 5. The injected amplitude and the width agree on which arms are narrow")
    add("")
    add("Sorting the ABSENT arms by injected sigma_l reproduces the width ordering, with one")
    add("group near 0.009-0.010 (peak/CMS 0.73-0.82) and another near 0.0114-0.0126")
    add("(0.906-1.007). The two anchors at 0.0171-0.0176 overshoot to 1.36-1.39. So within a")
    add("fixed mean-map form the amplitude orders the width, which is what section 1.65 found")
    add("and what its withdrawn correlation coefficient was trying to say.")
    add("")
    add("## Columns this table does NOT provide")
    add("")
    add("* **encoder error.** The arms are ordered here on the decoder. The encoder has no valid")
    add("  number yet: the old metric was withdrawn (section 1.72-A) and")
    add("  `encoder_inversion_test.py` is its replacement, run separately.")
    add("* **whether a width is CORRECT or merely close.** peak/CMS is relative to our own CMS")
    add("  three-Gaussian fit, while the Delphes/CMS resolution disagreement is 22 %")
    add("  (section 1.53). \"Correct\" therefore needs a declared reference. That is step 2.")
    add("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
