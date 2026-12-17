from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tables/make_table1.py')
t=p.read_text(encoding='utf-8')
old='''    n_pass = int(row.get("n_pass", row.get("oos_pass")))
    n_tot = int(row.get("n", row.get("oos_n")))
'''
new='''    n_pass = int(row.get("n_pass", row.get("oos_pass", row.get("pass"))))
    n_tot = int(row.get("n", row.get("oos_n")))
'''
assert old in t
t=t.replace(old,new)
old2='''    pct = 100.0 * n_pass / n_tot
'''
new2='''    pct = (100.0 * float(row["pass_fraction"]) if "pass_fraction" in row
           else 100.0 * n_pass / n_tot)
'''
assert old2 in t
t=t.replace(old2,new2)
old3='''    same = _load("ml/same_estimator_rerun.json")["benchmark_table"]
    fam_hist = _load("ml/family_hist_benchmark.json")
'''
new3='''    same = _load("ml/same_estimator_rerun.json")["benchmark_table"]
    fam_hist = _load("ml/family_hist_benchmark.json")
    # The matched-protocol family rows are the ones quoted in the revised Table I.
    # Fall back to the archived estimators when the matched run has not been made.
    proto_path = RES / "ml/protocol_matched_benchmark.json"
    if proto_path.is_file():
        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        fam_soft = proto["table1_family"]["soft"]
        fam_hist_row = proto["table1_family"]["hist"]
    else:
        fam_soft = same["family"]["out_of_sample"]
        fam_hist_row = fam_hist["out_of_sample"]
'''
assert old3 in t
t=t.replace(old3,new3)
t=t.replace('("Rochester-inspired family, soft width", same["family"]["out_of_sample"], 5, True),','("Rochester-inspired family, soft width", fam_soft, 5, True),')
t=t.replace('("Rochester-inspired family, histogram width", fam_hist["out_of_sample"], 5, False),','("Rochester-inspired family, histogram width", fam_hist_row, 5, False),')
p.write_text(t,encoding='utf-8')
print('patched')
