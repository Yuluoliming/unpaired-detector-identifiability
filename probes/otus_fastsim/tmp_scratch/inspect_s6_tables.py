
import json, pathlib
for name in ("S6_baselines_val","S6_baselines_crossprocess","S6_baselines_aprime_c1"):
    d=json.load(open(f"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/{name}.json",encoding="utf-8"))
    print("==",name,"top",sorted(d)[:12])
    rows=d.get("rows") or d.get("records") or []
    print("n rows",len(rows))
    if rows: print("row keys", sorted(rows[0]))
    for r in rows:
        print(f"  {r.get('model')} {r.get('dataset')} rows={r.get('n_rows')} a={r.get('n_a')} b={r.get('n_b')} "
              f"C1={r.get('C1',{}).get('n_cells_exceed_f3')}/{r.get('C1',{}).get('n_cells_exceed_f5')} "
              f"C2={r.get('C2',{}).get('n_groups_pass')}/{r.get('C2',{}).get('n_groups')} "
              f"C3={r.get('C3',{}).get('n_cells_exceed')} "
              f"C4med={r.get('C4',{}).get('z_median')} C4max={r.get('C4',{}).get('z_max')} "
              f"gt3={r.get('C4',{}).get('n_cells_abs_z_gt_3')} s={r.get('timing_seconds')}")
