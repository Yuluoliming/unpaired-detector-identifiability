import json, math
R=json.load(open("reference_results.json"))["configurations"]; K=json.load(open("fixed_point_k3_check.json"))["configurations"]
worst=0;n=0;nanok=True
def num(a): return None if a is None or (isinstance(a,float) and math.isnan(a)) else a
for cid in R:
    assert R[cid]["excluded_cells"]==K[cid]["excluded_cells"],cid
    for v in R[cid]["variants"]:
        for c,r in R[cid]["variants"][v]["cells"].items():
            k=K[cid]["variants"][v]["cells"][c]
            for q in ("delta1e4","s","chi2","err_delta1e4","err_s","err_delta_cross","err_s_cross"):
                a,b=num(r[q]),num(k[q])
                if a is None or b is None: nanok&=(a is None)==(b is None); continue
                worst=max(worst,abs(a-b));n+=1
            assert r["at_bound"]==k["at_bound"]
        for q in ("combined_delta1e4","combined_s"):
            for f in ("mean","err","chi2"):
                worst=max(worst,abs(R[cid]["variants"][v][q][f]-K[cid]["variants"][v][q][f]));n+=1
print("largest difference",worst,"quantities",n,"nan pattern same",nanok)
