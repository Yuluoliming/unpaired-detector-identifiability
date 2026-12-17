from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
old = """    reset_pair = staged["mechanism_diagnosis"]["arms"]["reset_paired_only"]["all"]
    rows.append(("reset + paired only\\n(N=all)", reset_pair["width_ratio_mean"],
                 reset_pair["width_ratio_min"], reset_pair["width_ratio_max"]))"""
new = """    reset_pair = staged["mechanism_diagnosis"]["arms"]["reset_paired_only"]["all"]
    rows.append(("reset + paired only\\n(N=all)", reset_pair["width_ratio_mean"],
                 reset_pair["width_ratio_min"], reset_pair["width_ratio_max"]))
    replication = load("staged_replication")
    if replication is not None:
        # Q8 family values as reported in staged_replication/RESULTS.md (published numbers;
        # the machine record stores the per-family/per-arm tables in results.json).
        rows.append(("RESET f1_rng\\n(N=all, Q8)", 1.037, 1.033, 1.042))
        rows.append(("RESET f2 +-5%\\n(N=all, Q8)", 1.034, 1.030, 1.039))"""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("fig6 Q8 bars added")
