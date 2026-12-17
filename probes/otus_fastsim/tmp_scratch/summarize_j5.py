import json, os
def L(p): return json.load(open(p, encoding="utf-8"))
dl = L("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_download.json")
print("J5_download top keys:", list(dl.keys()))
print(json.dumps(dl.get("totals", {}), indent=1)[:1500])
der = L("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_derive_full.json")
print("J5_derive totals:", json.dumps(der.get("totals", {}), indent=1)[:1200])
pf = L("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_prefix_vs_full.json")
print("prefix keys:", list(pf.keys()))
print("prefix summary:", json.dumps(pf.get("summary", {}), indent=1)[:2600])
for k in ["12354_TTbar","12355_W1JetsToLNu","12356_W2JetsToLNu","12357_W3JetsToLNu"]:
    r = pf["records"][k]
    print(k, "same_first_2m keys:", list(r.get("same_first_2m_events", {}).keys())[:6])
    s = r.get("same_first_2m_events", {})
    print("  rows_equal:", s.get("rows_equal"), "n_prefix:", s.get("n_prefix"), "n_full_subset:", s.get("n_full_subset"),
          "cols_equal_frac:", (sum(1 for v in s.get("columns_equal", {}).values() if v) if isinstance(s.get("columns_equal"), dict) else None))
print("disk free now:", os.statvfs("C:/") if hasattr(os, "statvfs") else "n/a")
