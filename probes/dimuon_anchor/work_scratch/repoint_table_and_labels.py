"""Point the closure-table generator and the audit labels at the delivered model.

Two leftovers from the v17 era:
  * make_closure_table.py still read v17_jpsi_only, so paper/tables/closure.tex was never
    regenerated after the switch and still showed the old per-region counts;
  * audit_paper_numbers.py read the right file but labelled it "v17 hist_validation",
    which made a genuine mismatch look like a formatting problem.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_closure_table.py")
s = p.read_text(encoding="utf-8")
s = s.replace('HV = ROOT / "results" / "ml" / "v17_jpsi_only" / "hist_validation.json"',
              'HV = ROOT / "results" / "ml" / "v26_meanlim" / "hist_validation.json"')
s = s.replace('FIT = ROOT / "results" / "ml" / "fit_report_v17_jpsi_only.json"',
              'FIT = ROOT / "results" / "ml" / "fit_report_v26_meanlim.json"')
s = s.replace("v17_jpsi_only/hist_validation.json", "v26_meanlim/hist_validation.json")
p.write_text(s, encoding="utf-8", newline="\n")
print("closure table generator repointed")

q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
t = q.read_text(encoding="utf-8")
t = t.replace('"v17 hist_validation"', '"v26 hist_validation"')
q.write_text(t, encoding="utf-8", newline="\n")
print("audit labels corrected")
