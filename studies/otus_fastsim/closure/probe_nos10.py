import json,sys
sys.stdout.reconfigure(encoding="utf-8")
def dump(f,tag):
    d=json.load(open(f,encoding="utf-8"))["cases"][tag]
    print("==",tag,"agg",json.dumps(d["merged_aggregate"])[:120])
    for k in sorted(d["cells"], key=lambda s:int(s)):
        c=d["cells"][k]
        print("  cell %2s mu_O %.4f mu_E %.4f sig_O %.4f sig_E %.4f rel_mu %+7.3f rel_sig %+8.2f chi2 %.2f/%.2f" % (
          k,c["mu_O"],c["mu_E"],c["sigma_O"],c["sigma_E"],c["rel_mu_pct"],c["rel_sigma_pct"],c["chi2_ndf_O"],c["chi2_ndf_E"]))
dump("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggnos.json","conia_ups1s_nos10")
dump("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json","conia_ups1s_nominal")
