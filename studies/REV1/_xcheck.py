import sys
import json
import statistics as st

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
cur = json.load(open(ROOT + r"\studies\IDN-B3-r\S2_runs.json", encoding="utf-8"))["runs"]
REF = {"a": 7.0e-5, "kappa": 1.1e-2, "c": 1.0e-4, "s": 1.0e-4, "d": 5.0e-4}
SHORT = {"a": "A", "kappa": "k", "c": "c", "s": "s", "d": "d"}

out = []
for cfg in ["w1_hl+anc_b16k", "anc_b16k", "w1_hl_b16k", "w1_hl_b4k", "paired_b4k"]:
    g = [r for r in cur if r["config"] == cfg and r["steps"] == 3000]
    gz = [r for r in g if r["start"] == "zero"]
    gm = [r for r in g if r["start"] == "moved"]
    out.append("== " + cfg + " 3000 steps  n_zero=" + str(len(gz)) + " n_moved=" + str(len(gm)))
    for p in ["a", "kappa", "c", "s", "d"]:
        for i in (0, 1):
            z = [r["theta"][p][i] / REF[p] for r in gz]
            m = [r["theta"][p][i] / REF[p] for r in gm]
            gap = abs(st.mean(z) - st.mean(m))
            out.append("  " + SHORT[p] + ("[bar]" if i == 0 else "[end]")
                       + " zero/ref per seed=[" + ", ".join(format(v, ".4f") for v in z) + "]"
                       + "  mean=" + format(st.mean(z), ".4f")
                       + " | moved mean=" + format(st.mean(m), ".4f")
                       + " | gap=" + format(gap, ".4f"))
    if cfg == "w1_hl+anc_b16k":
        out.append("  probe_z.mcos per run: " + ", ".join(
            r["start"] + "/" + str(r["seed"]) + "=" + format(r["probe_z"]["mcos"], ".4f")
            + "(x1e2=" + format(abs(r["probe_z"]["mcos"]) * 100, ".2f") + ")" for r in g))
        out.append("  test.corr_pm per run: " + ", ".join(format(r["test"]["corr_pm"], ".5f") for r in g))
        out.append("  probe_z all keys max|.|: " + ", ".join(
            k + "=" + format(max(abs(r["probe_z"][k]) for r in g), ".4f") for k in sorted(g[0]["probe_z"])))
    out.append("")

g = [r for r in cur if r["config"] == "w1_hl_b16k" and r["steps"] == 3000]
zes = [r["theta"]["s"][1] / REF["s"] for r in g if r["start"] == "zero"]
mov = [r["theta"]["s"][1] / REF["s"] for r in g if r["start"] == "moved"]
out.append("sec1.3 endcap s, w1_hl_b16k 3000: zero per seed=[" + ", ".join(format(v, ".4f") for v in zes)
           + "] moved per seed=[" + ", ".join(format(v, ".4f") for v in mov) + "]")
g12 = [r for r in cur if r["config"] == "w1_hl_b16k" and r["steps"] == 12000]
out.append("sec1.3 endcap s, 12000: " + ", ".join(r["start"] + "=" + format(r["theta"]["s"][1] / REF["s"], ".4f") for r in g12))
paired_s = [r["theta"]["s"][1] / REF["s"] for r in cur if r["config"] == "paired_b4k"]
out.append("paired endcap s/ref (n=" + str(len(paired_s)) + "): " + ", ".join(format(v, ".4f") for v in paired_s))

w1 = [r for r in cur if r["config"] == "w1_hl_b16k" and r["steps"] == 3000]
out.append("")
out.append("sec1.5 w1_hl_b16k c,s seed-mean/ref:")
for p in ["c", "s"]:
    for i in (0, 1):
        z = [r["theta"][p][i] / REF[p] for r in w1 if r["start"] == "zero"]
        out.append("  " + p + ("[bar]" if i == 0 else "[end]") + " mean=" + format(st.mean(z), ".3f"))
w4 = [r for r in cur if r["config"] == "w1_hl_b4k" and r["steps"] == 3000]
for p in ["c", "s"]:
    for i in (0, 1):
        z = [r["theta"][p][i] / REF[p] for r in w4 if r["start"] == "zero"]
        out.append("  b4k " + p + ("[bar]" if i == 0 else "[end]") + " mean=" + format(st.mean(z), ".3f"))
b4s = [r["theta"]["s"][1] / REF["s"] for r in w4 if r["start"] == "zero"]
out.append("  b4k 3000 endcap s per seed (zero): " + ", ".join(format(v, ".3f") for v in b4s))
allcs = [abs(r["theta"][p][i] / REF[p]) for r in cur for p in ["c", "s"] for i in (0, 1)]
out.append("sec1.5 max over ALL c,s components, ALL trainings (any config/steps/seed/start) = " + format(max(allcs), ".3f"))
zs = [abs(r["theta"][p][i] / REF[p]) for r in cur if r["start"] == "zero" for p in ["a", "kappa", "c", "s", "d"] for i in (0, 1)]
out.append("max |zero/ref| over ALL params, ALL zero-start trainings = " + format(max(zs), ".3f"))

out.append("")
out.append("sec3 end para: mcos max|.| (w1_hl+anc_b16k, 3000) = " + format(max(abs(r["probe_z"]["mcos"]) for r in
           [x for x in cur if x["config"] == "w1_hl+anc_b16k" and x["steps"] == 3000]), ".4f"))
out.append("sec1.5: max|mcos| over ALL zero-start w1_hl_b16k 3000 runs = " + format(max(abs(r["probe_z"]["mcos"]) for r in w1 if r["start"] == "zero"), ".4f"))
out.append("  per seed: " + ", ".join(format(r["probe_z"]["mcos"], ".4f") for r in w1 if r["start"] == "zero"))
out.append("sec1.5: max|probe_z| over all keys, w1_hl_b16k zero 3000 = " +
           format(max(abs(r["probe_z"][k]) for r in w1 if r["start"] == "zero" for k in r["probe_z"]), ".4f"))
gg = [x for x in cur if x["config"] == "w1_hl+anc_b16k" and x["steps"] == 3000]
gz = [x for x in gg if x["start"] == "zero"]
gm = [x for x in gg if x["start"] == "moved"]
r1vals = []
for p in ["a", "kappa", "c", "d"]:
    for i in (0, 1):
        mz = st.mean([x["theta"][p][i] for x in gz]) / REF[p]
        mm = st.mean([x["theta"][p][i] for x in gm]) / REF[p]
        r1vals.append(abs(mz))
        r1vals.append(abs(mm - mz))
out.append("R1 check: w1_hl+anc_b16k 3000, max of |zero/ref| and gap over A,k,c,d = " + format(max(r1vals), ".4f"))
kk = {}
for cfg in ["w1_hl_b4k", "w1_hl_b16k"]:
    xs = [x for x in cur if x["config"] == cfg and x["steps"] == 3000 and x["start"] == "zero"]
    for i in (0, 1):
        kk[(cfg, i)] = st.mean([x["theta"]["kappa"][i] for x in xs])
for i, nm in ((0, "barrel"), (1, "endcap")):
    a4 = abs(kk[("w1_hl_b4k", i)])
    a16 = abs(kk[("w1_hl_b16k", i)])
    out.append("R3 " + nm + ": mean_kappa b4k=" + format(kk[("w1_hl_b4k", i)], ".6f")
               + " b16k=" + format(kk[("w1_hl_b16k", i)], ".6f")
               + " shrink=" + format((a4 - a16) / a4 * 100, ".3f"))
txt = "\n".join(out)
print(txt)
open(ROOT + r"\studies\REV1\_xcheck.txt", "w", encoding="utf-8").write(txt)