from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
old = """    rows = []
    if isinstance(runs, dict):
        for name, entry in runs.items():
            ratio = ratio_of(entry)
            if ratio is not None:
                rows.append((str(name).replace("Run_H_kneeAmpTrain_", ""), ratio))"""
new = """    rows = []
    if isinstance(runs, dict):
        for name, entry in runs.items():
            ratio = ratio_of(entry)
            if ratio is not None:
                label = str(name)
                if label == "Run_H_kneeAmpTrain":
                    label = "ref(1701)"
                else:
                    label = label.replace("Run_H_kneeAmpTrain_", "")
                rows.append((label, ratio))"""
assert old in t
t = t.replace(old, new)
old2 = """    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        ratio = ratio_of(reference)
        if ratio is not None:
            rows.append(("ref(1701)", ratio))"""
new2 = """    if reference_path.exists() and not any(label.startswith("ref") for label, _ in rows):
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        ratio = ratio_of(reference)
        if ratio is not None:
            rows.append(("ref(1701)", ratio))"""
assert old2 in t
t = t.replace(old2, new2)
p.write_text(t, encoding="utf-8")
print("fig4 ref handling patched")
