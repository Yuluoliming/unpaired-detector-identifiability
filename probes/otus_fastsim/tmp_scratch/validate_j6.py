import json, os, re
P = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json"
txt = open(P, encoding="utf-8").read()
print("size", len(txt), "Infinity token:", "Infinity" in txt, "NaN token:", "NaN" in txt)
d = json.loads(txt)
print("top keys:", list(d.keys()))
print("category:", d["conclusion"]["category"], "|", d["conclusion"]["category_label_zh"])
print("one_line:", d["conclusion"]["one_line"][:400])
print("cut primary:", d["proposed_proxy_cut"]["primary"]["expression"])
print("residual after cut:", json.dumps(d["proposed_proxy_cut"]["primary"]["rationale_numbers"], indent=1)[:1200])
print("optional:", d["proposed_proxy_cut"]["optional_second_condition"]["residual"])
print("for_j10:", json.dumps(d["for_j10"], indent=1)[:900])
print("figures:", [f["file"] for f in d["figures"]])
for f in d["figures"]:
    print("  exists", os.path.exists(f["file"]), f["file"])
# validate evidence paths within this file
def get(doc, path):
    cur = doc
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur
bad = 0
for e in d["conclusion"]["evidence"]:
    if e["source"].endswith("J6_ttbar_dphi.json"):
        try:
            v = get(d, e["path"])
            ok = (v is None and e["value"] is None) or (abs(float(v) - float(e["value"])) <= 1e-12 * max(1.0, abs(float(v))))
            if not ok:
                print("MISMATCH", e["path"], v, e["value"]); bad += 1
        except Exception as ex:
            print("PATHFAIL", e["path"], ex); bad += 1
print("evidence entries:", len(d["conclusion"]["evidence"]), "bad:", bad)
print("measurements sha:", d["inputs"]["measurements"]["sha256_after_sanitize"][:16], "probe sha:", d["inputs"]["probe"]["sha256"][:16])
print("section keys:", list(d["section_5_dR_composition"].keys()))
print("deta after cut:", json.dumps(d["section_3_deta_control"]["matching_cut_effect"], indent=1)[:900])
