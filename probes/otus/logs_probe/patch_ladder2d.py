from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")
old = """    markdown += [
        "",
        "## Read","""
new = """    if upsilon_summary:
        markdown += [
            "",
            "## Held-out Upsilon 1S readout (never used in any fit or scan)",
            "",
            "| scale | 1S sigma [MeV] | 1S / CMS |",
            "|---|---|---|",
        ]
        for row in upsilon_rows:
            markdown.append(
                f"| {row['scale']:.3f} | {row['sigma_mev']:.2f} | {row['sigma_over_cms']:.3f} |"
            )
        markdown += [
            "",
            f"*1S/CMS per unit scale:* {upsilon_summary['one_s_over_cms_per_unit_scale']:.4f} "
            f"(rel. rms residual {upsilon_summary['relative_rms_residual'] * 100:.2f}%); "
            f"implied scale for 1S/CMS=1: **{upsilon_summary['implied_scale_1S_target']:.4f}**.",
            "",
            f"At the in-domain best scale ({upsilon_summary['one_s_at_in_domain_best_scale']['scale']:.4f}) "
            f"the held-out 1S reads **{upsilon_summary['one_s_at_in_domain_best_scale']['one_s_over_cms']:.3f} x CMS**; "
            f"the inconsistency factor between the 1S target and the in-domain requirement set is "
            f"**{upsilon_summary['inconsistency_factor_1S_vs_in_domain']:.3f}x**.",
        ]
    markdown += [
        "",
        "## Read","""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("markdown patch ok")
