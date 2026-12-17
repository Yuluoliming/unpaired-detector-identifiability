import json
def sk(d, depth=0, maxd=3):
    if depth > maxd: return "..."
    if isinstance(d, dict):
        return {k: sk(v, depth+1, maxd) for k, v in list(d.items())[:12]}
    if isinstance(d, list):
        return ["list[%d]" % len(d)] + ([sk(d[0], depth+1, maxd)] if d else [])
    return type(d).__name__
with open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json", encoding="utf-8") as f:
    m = json.load(f)
print("MEAS TOP:", list(m.keys()))
print("overall ttbar B keys:", list(m["overall"]["ttbar"]["B"].keys()))
print("dphi sample:", json.dumps(m["overall"]["ttbar"]["B"]["dphi"]))
print("qa sample:", json.dumps(m["overall"]["ttbar"]["B"]["qdphi"])[:400])
print("charge_deflection keys:", list(m["charge_deflection"].keys()))
print("cd sample names:", list(m["charge_deflection"]["samples"].keys()) if "samples" in m["charge_deflection"] else "n/a")
first = m["charge_deflection"]["samples"][list(m["charge_deflection"]["samples"].keys())[0]]
print("cd sample keys:", list(first.keys()))
print("cd bins[0]:", json.dumps(first["bins"][0])[:600])
print("cd slopes:", json.dumps(first.get("slopes"))[:600])
print("group_comparison keys:", list(m["group_comparison"].keys()))
print("gc cal keys:", list(m["group_comparison"]["calibers"].keys()))
print("gc var keys:", list(m["group_comparison"]["calibers"]["B"].keys()))
print("gc table keys:", list(m["group_comparison"]["calibers"]["B"]["variable_tables"].keys()))
print("gc bin sample:", json.dumps(m["group_comparison"]["calibers"]["B"]["variable_tables"]["abs_dxy"]["bins"][0])[:1200])
print("ambiguity keys:", list(m["matching_ambiguity"].keys()))
print("amb cal B keys:", list(m["matching_ambiguity"]["by_caliber"]["B"].keys()))
print("cut row keys:", list(m["proxy_cut_scan"]["by_caliber"]["B"][0].keys()))
print("cut note:", m["proxy_cut_scan"].get("note"))
with open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/t7a_j6_probe.json", encoding="utf-8") as f:
    p = json.load(f)
print("PROBE TOP:", list(p.keys()))
print("overall_std:", json.dumps(p["overall_std"]))
print("summary:", json.dumps(p["summary"]))
print("tail_comp B:", json.dumps(p["tail_composition"]["ttbar_B"]))
print("keys:", json.dumps(p["keys"]))
