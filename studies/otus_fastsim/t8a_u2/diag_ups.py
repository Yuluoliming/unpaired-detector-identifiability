import json,os,glob,datetime
U2 = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2"


def _p(rel):
    # M4 fix 7 (2026-12-08): a plan.json written before M4 holds paths relative to the old project root, all under
    # work/u2_tmp/ (moved whole to studies\otus_fastsim\t8a_u2); one written since holds absolute paths
    return os.path.join(U2, rel[len("work/u2_tmp/"):]) if rel.startswith("work/u2_tmp/") else rel


plan=json.load(open("D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json",encoding="utf-8"))
s=[x for x in plan["samples"] if x["name"]=="ups1s"][0]
print("n_batches plan",s["n_batches"],"n_events",s["n_events"])
for ch in s["chain_list"]:
    nb=ch["batches"]
    done=[b for b in nb if os.path.exists(_p(b["csv"])+".done")]
    print("chain",ch["chain"],"batches",len(nb),"done",len(done))
    for b in nb:
        csvp=_p(b["csv"]); dp=csvp+".done"; logp=_p(b["log"])
        rows=-1
        if os.path.exists(csvp):
            with open(csvp,encoding="utf-8",errors="replace") as f:
                rows=sum(1 for _ in f)-1
        print("  b%03d"%b["batch"],"csv" if os.path.exists(csvp) else "-","done" if os.path.exists(dp) else "-",
              "rows",rows,"mtime",datetime.datetime.fromtimestamp(os.path.getmtime(dp)).strftime("%H:%M:%S") if os.path.exists(dp) else "",
              "seed",b["seed"])
    break
