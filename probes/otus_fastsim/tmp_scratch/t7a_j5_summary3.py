# -*- coding: utf-8 -*-
import json
q = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json", encoding="utf-8"))
print("schema", q["schema"], "elapsed", q.get("elapsed_s"))
for key, rec in q["records"].items():
    s2 = rec.get("same_first_2m_events", {})
    print("\n##", key, "first2m rows_equal", s2.get("rows_equal"), "cols_equal", s2.get("columns_equal") if not isinstance(s2.get("columns_equal"), list) else all(s2["columns_equal"].values()))
    gc = rec.get("golden_check", {})
    print("  golden_check pass=", gc.get("pass"), "n_mismatch=", gc.get("n_mismatch"))
    pv = rec.get("prefix_vs_full", {})
    for cal in ("A","B"):
        cc = pv["calibers"][cal]
        print("  caliber", cal, "full_sample", json.dumps(cc.get("full_sample",{}).get("max_abs_diff", cc.get("full_sample",{})), ensure_ascii=False)[:400])
        m = cc.get("max_abs_diff", {})
        for qn in ("r_k","d_eta","d_phi"):
            if qn in m:
                print("   ", qn, {k: {kk: (round(vv,8) if isinstance(vv,float) else vv) for kk,vv in v.items()} for k,v in m[qn].items()})
    # N of the notable cells
    for cal, cellid in (("A",15),("A",5),("A",10),("A",11)):
        cells = pv["calibers"][cal]["cells"]
        c = [x for x in cells if x.get("cell")==cellid]
        if c:
            cur=c[0]
            print("   cell",cellid,"N_prefix",cur.get("N_prefix"),"N_full",cur.get("N_full"), "r_k",json.dumps(cur.get("r_k",{}),ensure_ascii=False)[:300])
    print("  ks:", json.dumps(rec.get("prefix_vs_full",{}).get("ks",{}), ensure_ascii=False)[:700])
print("\nKS summary:", json.dumps(q["summary"].get("ks"), ensure_ascii=False)[:800])
print("\nkeys of records[0] prefix_vs_full:", list(q["records"]["12354_TTbar"]["prefix_vs_full"].keys()))
