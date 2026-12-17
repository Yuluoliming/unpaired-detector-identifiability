import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_manifest.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json": "pass-count ambiguity",',
'''    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json": "seed scatter",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_by_two.json": "2x2 design",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/half_anchor_offset.json": "anchor offset between halves",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json": "event-level common-mode bound",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pass_convention.json": "acceptance-band convention",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/reproducibility_check.json": "reproducibility claim",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/progress.json": "objective completion and strength",''')
p.write_text(s, encoding="utf-8", newline="\n")
print("manifest consumer list extended")
