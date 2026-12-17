"""Every analysis script that should follow the delivered checkpoint now imports it.

Hard-coded v17 literals were scattered across seven scripts, so switching the deliverable
to v26 left the supporting measurements describing a model that is no longer shipped. The
root fix is to remove the literals: anything that means "the delivered one" imports
DELIVERED from ml.fastsim, and only the explicit arm comparisons keep their own lists.

Files that legitimately enumerate several checkpoints (checkpoint_gauge_compare,
core_shape_compare, mass_preservation_compare) are left alone.
"""
import pathlib
import re

PATCH = {
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/closure_uncertainties.py": [
        ('HV = ROOT / "results" / "ml" / "v17_jpsi_only" / "hist_validation.json"',
         'HV = ROOT / "results" / "ml" / "v26_meanlim" / "hist_validation.json"')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/gauge_narrow_window.py": [
        ('ck = torch.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt", map_location="cpu")',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         '    ck = torch.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / DELIVERED, map_location="cpu")'),
        ('"delivered_checkpoint": "v17_jpsi_only"}',
         '"delivered_checkpoint": DELIVERED}')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/background_model_sensitivity.py": [
        ('CKPT = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt"',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         'CKPT = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / Path(DELIVERED)')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/clip_test.py": [
        ('CKPT = ROOT / "results" / "ml" / "neural_response_v17_jpsi_only.pt"',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         'CKPT = ROOT / "results" / "ml" / DELIVERED')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/gauge_background_subtracted.py": [
        ('CKPT = ROOT / "results" / "ml" / "neural_response_v17_jpsi_only.pt"',
         'from ml.fastsim import DELIVERED  # noqa: E402\n'
         'CKPT = ROOT / "results" / "ml" / DELIVERED')],
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/benchmark_seed_robustness.py": [
        ('"seed 0 (delivered)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json",\n'
         '                           "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v17_jpsi_only.json"),',
         '"seed 0 (delivered, v26)": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",\n'
         '                               "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"),')],
}

for rel, pairs in PATCH.items():
    p = pathlib.Path(rel)
    if not p.exists():
        print(f"  MISSING {rel}")
        continue
    s = p.read_text(encoding="utf-8")
    done = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new, 1)
            done += 1
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"  {rel}: {done}/{len(pairs)}")

# any surviving literal is now a defect
left = []
for p in pathlib.Path("code").rglob("*.py"):
    t = p.read_text(encoding="utf-8", errors="ignore")
    if "v17_jpsi_only" in t and "compare" not in p.name:
        left.append(p.as_posix())
print("\nremaining non-comparison references:", left or "none")
