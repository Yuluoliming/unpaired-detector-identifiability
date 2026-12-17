"""Repoint the scripts that feed the paper, and leave the historical diagnostics alone.

The remaining v17 references split into two kinds:
  * analyses whose output the paper quotes -- these must follow the delivered model;
  * one-off diagnostics from the investigation (gauge_three_metrics, w1_decomposition,
    clip_test, ...) -- these are the record of how the defects were found, and their
    conclusions are already superseded in the manifest. They keep their literals on
    purpose so the history stays reproducible.
"""
import pathlib

PATCH = {
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py": [
        ('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json',
         'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_closure_table.py": [
        ('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json',
         'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_peak_comparison.py": [
        ('CKPT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt"',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         'CKPT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / DELIVERED')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/per_event_posterior.py": [
        ('CKPT = ROOT / "results" / "ml" / "neural_response_v17_jpsi_only.pt"',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         'CKPT = ROOT / "results" / "ml" / DELIVERED')],
}
for rel, pairs in PATCH.items():
    p = pathlib.Path(rel)
    if not p.exists():
        print(f"  MISSING {rel}")
        continue
    s = p.read_text(encoding="utf-8")
    n = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new, 1)
            n += 1
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"  {rel}: {n}/{len(pairs)}")
