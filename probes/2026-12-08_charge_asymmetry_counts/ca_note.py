"""Write NOTE.md and csv tables from results.json (every number comes from the json). Probe; one implementation; sandbox numbers."""
import json, os, numpy as np
P = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(P, "results.json")))
G = r["M1"]["grid"]; PT = G["pt_edges"]; ET = G["abs_eta_edges"]
pl = ["%g-%g" % (PT[i], PT[i + 1]) for i in range(len(PT) - 1)]
el = ["%g-%g" % (ET[i], ET[i + 1]) for i in range(len(ET) - 1)]
f = lambda x, n=4: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%." + str(n) + "f") % x
# csv per dataset
for k in ["tau_tight", "tau_lite", "dm_lite", "sim_lite", "sim_tight"]:
    t = r["M1"][k]
    with open(os.path.join(P, "m1_%s.csv" % k), "w") as fh:
        fh.write("pt,abs_eta,Nplus,Nminus,nonG_plus,nonG_minus,nonG_diff,e_nonG_diff,R,eR\n")
        for i in range(len(pl)):
            for j in range(len(el)):
                fh.write(",".join([pl[i], el[j]] + [str(t[a][i][j]) for a in ["Nplus", "Nminus", "nong_plus", "nong_minus", "nong_diff", "e_nong_diff", "R", "eR"]]) + "\n")
with open(os.path.join(P, "m2_double_ratios.csv"), "w") as fh:
    fh.write("pt,abs_eta,DM_over_Tau,err,DM_over_Sim,err,Tau_over_Sim,err\n")
    for i in range(len(pl)):
        for j in range(len(el)):
            fh.write(",".join([pl[i], el[j]] + sum([[str(r["M2"][n]["ratio"][i][j]), str(r["M2"][n]["err"][i][j])] for n in ["dm_over_tau", "dm_over_sim", "tau_over_sim"]], [])) + "\n")
L = []; w = L.append
M0 = r["M0"]; pr = r["predictions"]
w("# Charge dependence of muon keeping: tag-and-probe counts (2026-12-08)")
w("\nLabel: probe; one implementation; sandbox numbers. Counting and tabulating only; nothing here is converted into an effect on a fitted parameter.\n")
w("## What it asks\nHow differently are mu+ and mu- kept, versus probe pT and |eta|, in TauPlusX (muon + tau-leg / single-muon triggers), DoubleMuParked (dimuon triggers) and DYJetsToLL simulation?\n")
w("## Definitions\n- Event: nMuon == 2, opposite charge, both pT > 3.5 GeV, |eta| < 2.4; mass from the two muons (m_mu = 0.1056583745). Z window 81-101 GeV; sides 60-76 and 106-120.\n- Global: Muon_dxy > -900.\n- Tag-lite: pT > 25, |eta| < 2.1, Global, |dxy| < 0.045 cm, |dz| < 0.2 cm, pfRelIso04_all < 0.12. Tag-tight: tag-lite and tightId (TauPlusX, simulation only).\n- Probe: the other muon, no requirement; both orders count if both are tags. pT >= 200 probes are outside the grid (counts in the json, `M1.grid.overflow_pt_ge_200_or_other`, about 1.2-1.3 thousand per dataset).\n- Trigger (TauPlusX, simulation): union of HLT_IsoMu24_eta2p1, HLT_IsoMu24, HLT_IsoMu17_eta2p1_LooseIsoPFTau20. No trigger matching exists, so the tag need not be the trigger muon. DoubleMuParked: no trigger information.\n- Errors: Poisson on N+ and N- for R; binomial for non-Global shares. Simulation is unweighted.\n- Grid: pT edges %s; |eta| classes %s; DR = R(DoubleMuParked)/R(TauPlusX). Trigger overlap in TauPlusX: each single bit keeps %s of the union of OS 60-120 pairs.\n" % (PT, ET, ", ".join("%.1f %%" % (100 * r["M4"]["per_bit"]["tau:" + h]["pairs_os_60_120"] / r["M4"]["per_bit"]["tau:any"]["pairs_os_60_120"]) for h in ["HLT_IsoMu24_eta2p1", "HLT_IsoMu24", "HLT_IsoMu17_eta2p1_LooseIsoPFTau20"])))
w("## Known answers")
a = M0["a"]; b = M0["b"]
w("- M0a: OS exactly-two-muon pairs 60 < m < 120 in DoubleMuParked B+C = %d (required 5,840,185): **%s**. Both-global share = %.4f (required 0.9546): **%s**." % (a["n_os_pairs"], "PASS" if a["count_pass"] else "FAIL", a["both_global_share"], "PASS" if a["share_pass"] else "FAIL"))
w("- M0b: 10^6 fake probes, mu+ efficiency 2 %% lower (relative) in bin (pT %s, |eta| %s). Read-back efficiency difference %s, expected %s, se %s, pull %.2f; maximum |pull| over all 100 bin-cells %.2f. Pass criterion as written (3 se in the bin; I allowed 4.5 for the maximum over 100 cells): **%s**." % (pl[b["bin"][0]], el[b["bin"][1]], f(b["read_back_eff_diff"], 5), f(b["expected"], 5), f(b["se"], 5), b["pull_in_bin"], b["max_abs_pull_all_bins"], "PASS" if b["pass_3se"] else "FAIL"))
w("\n## M4 totals")
w("Entries read / exactly two muons / kinematic / OS / SS (kinematic) / 60<m<120 (OS+SS):\n")
w("| file | entries | nMuon==2 | kin | OS kin | SS kin | 60-120 |\n|---|---|---|---|---|---|---|")
for n, v in r["M4"]["reduce"].items():
    c = v["counts"]; w("| %s | %d | %d | %d | %d | %d | %d |" % (n, c["events"], c["nmu2"], c["kin"], c["os_kin"], c["ss_kin"], c["mass60_120"]))
w("\nZ window (81-101), OS, per trigger bit (events with at least one tag; probes):\n")
w("| set | OS pairs 60-120 | events lite | probes lite | events tight | probes tight |\n|---|---|---|---|---|---|")
for k, v in r["M4"]["per_bit"].items():
    w("| %s | %d | %d | %d | %s | %s |" % (k, v["pairs_os_60_120"], v["events_Zwindow_lite"], v["probes_Zwindow_lite"], v.get("events_Zwindow_tight", "-"), v.get("probes_Zwindow_tight", "-")))
w("\n## M1 / M2 (full grids in csv files)\nFiles: m1_<set>.csv (N+, N-, non-Global shares per charge, their difference and error, R and its error per bin) and m2_double_ratios.csv.\n")
w("Totals of probes (+ / -): " + "; ".join("%s %d / %d" % (k, r["M1"][k]["probes_plus"], r["M1"][k]["probes_minus"]) for k in ["tau_tight", "tau_lite", "dm_lite", "sim_lite", "sim_tight"]) + ".\n")
w("### DR = R(DoubleMuParked)/R(TauPlusX), tag-lite, |eta| classes merged\n")
w("| pT bin | barrel (<1.2) DR | err | endcap (>=1.2) DR | err | R(DM) barrel | R(Tau) barrel | R(sim) barrel |\n|---|---|---|---|---|---|---|---|")
Mb, Me = r["M2_merged"]["barrel"], r["M2_merged"]["endcap"]
for i in range(len(pl)):
    w("| %s | %s | %s | %s | %s | %s | %s | %s |" % (pl[i], f(Mb["dm_over_tau"]["ratio"][i]), f(Mb["dm_over_tau"]["err"][i]), f(Me["dm_over_tau"]["ratio"][i]), f(Me["dm_over_tau"]["err"][i]),
                                                      f(Mb["R"]["dm_lite"][i]), f(Mb["R"]["tau_lite"][i]), f(Mb["R"]["sim_lite"][i])))
w("\nR(data)/R(simulation), merged (DM/sim barrel, endcap; Tau/sim barrel, endcap):\n")
w("| pT bin | DM/sim barrel | err | DM/sim endcap | err | Tau/sim barrel | err | Tau/sim endcap | err |\n|---|---|---|---|---|---|---|---|---|")
for i in range(len(pl)):
    w("| %s | " % pl[i] + " | ".join(f(x[n][k][i]) for x in (Mb, Me) for n in ["dm_over_sim", "tau_over_sim"] for k in ["ratio", "err"]) + " |")
w("\n### DR on the full grid (tag-lite; pT rows, |eta| columns; value +- err)\n")
w("| pT \\ |eta| | " + " | ".join(el) + " |\n|---|" + "---|" * len(el))
for i in range(len(pl)):
    w("| %s | " % pl[i] + " | ".join("%s +- %s" % (f(r["M2"]["dm_over_tau"]["ratio"][i][j]), f(r["M2"]["dm_over_tau"]["err"][i][j])) for j in range(len(el))) + " |")
w("\n### Non-Global probe share, charge difference (mu+ minus mu-) merged barrel/endcap, tag-lite\n")
w("| pT bin | set | barrel diff +- err | endcap diff +- err |\n|---|---|---|---|")
for k in ["tau_lite", "dm_lite", "sim_lite"]:
    t = r["M1"][k]
    for i in range(len(pl)):
        out = []
        for cls in ([0, 1], [2, 3, 4]):
            sh = [];
            for c, key in ((0, "nong_plus"), (1, "nong_minus")):
                Nn = np.array(t["Nplus" if c == 0 else "Nminus"])[i, cls]; s = np.array(t[key])[i, cls]
                n = Nn.sum(); p = np.nansum(s * Nn) / n if n else float("nan"); sh.append((p, np.sqrt(p * (1 - p) / n) if n else float("nan")))
            out.append("%s +- %s" % (f(sh[0][0] - sh[1][0], 5), f(np.hypot(sh[0][1], sh[1][1]), 5)))
        w("| %s | %s | %s | %s |" % (pl[i], k, out[0], out[1]))
w("\n### R for pT >= 30 GeV, 12 bins of signed eta (edges -2.4 ... 2.4 step 0.4)\n")
S = r["M2_signed_eta_pt_ge_30"]
w("| eta bin | R DM | err | R Tau | err | R sim | err | DM/Tau | err | DM/sim | err |\n|---|---|---|---|---|---|---|---|---|---|---|")
for j in range(12):
    w("| %.1f..%.1f | " % (S["eta_edges"][j], S["eta_edges"][j + 1]) + " | ".join(f(x) for x in [S["dm_lite"]["R"][j], S["dm_lite"]["eR"][j], S["tau_lite"]["R"][j], S["tau_lite"]["eR"][j], S["sim_lite"]["R"][j], S["sim_lite"]["eR"][j], S["dm_over_tau"]["ratio"][j], S["dm_over_tau"]["err"][j], S["dm_over_sim"]["ratio"][j], S["dm_over_sim"]["err"][j]]) + " |")
w("\n## M3: same-sign / opposite-sign (pairs with at least one tag-lite muon; trigger applied for Tau and simulation)\n")
w("| set | region | OS | SS | SS/OS | err |\n|---|---|---|---|---|---|")
for k, v in r["M3"].items():
    for rn, x in v.items():
        w("| %s | %s | %d | %d | %s | %s |" % (k, rn, x["OS"], x["SS"], f(x["ratio"], 5), f(x["err"], 5)))
w("\n## Predictions, judged literally (reading choices fixed in the docstring of ca_analyse.py before the run)")
pa = pr["PEa"]
w("- PE-a (3e5-3e6 probes, TauPlusX tag-lite, Z window): counts %s. **%s** (about 2x above the upper edge)." % (", ".join("%s %d" % (k, v) for k, v in pa["counts"].items()), "HIT" if pa["passes"] else "MISS"))
pb = pr["PEb"]
w("- PE-b (non-Global share equal within 0.3 %% abs. for bins with > 2e4 probes, TauPlusX): lite: %d bins, max |diff| %.5f; tight: %d bins, max |diff| %.5f. **%s**." % (pb["lite"]["n_bins"], pb["lite"]["max_abs_diff"], pb["tight"]["n_bins"], pb["tight"]["max_abs_diff"], "HIT" if pb["lite"]["passes"] else "MISS"))
pc = pr["PEc"]
w("- PE-c (|DR-1| < 1 %% for pT >= 30, |eta| < 2.1, > 2e4 probes in both): %d bins, max |DR-1| = %.5f. **%s**." % (pc["n_bins"], pc["max_abs_dev"], "HIT" if pc["passes"] else "MISS"))
pd_ = pr["PEd"]
w("- PE-d (some bin with pT < 20 or |eta| >= 2.1 has |DR-1| > 1 %% and > 2 errors): %d bins considered (>= 100 probes of each charge in both sets), %d deviate. **%s**." % (pd_["n_bins_considered"], pd_["n_deviating"], "HIT" if pd_["passes"] else "MISS"))
w("\n## What it does not show\n- No effect on any fitted parameter; no efficiency (no truth denominators in data); the tag-and-probe probe has no requirement but the pair must have two reconstructed muons with nMuon == 2, so probe 'keeping' means keeping as a reconstructed muon in a two-muon event, and is conditional on the tag.\n- No trigger matching; for TauPlusX the tag is not necessarily the muon that fired the trigger.\n- Both TauPlusX files are heavily skimmed on the muon triggers (each single bit keeps 96-98 % of the union of pairs, see M4), so the TauPlusX sample is not an independent trigger path for most of these events.\n- Background is not subtracted (M3 is only a gauge); pT < 8 GeV probes inside the Z window are few and carry large errors; simulation is unweighted.\n- Counts from one implementation, no second reading; not checked against another session.\n")
w("## Files\nProbe directory `probes/2026-12-08_charge_asymmetry_counts/`: ca_reduce.py, ca_analyse.py, ca_note.py, predictions.txt, results.json, m1_*.csv, m2_double_ratios.csv, logs/. Figure `figures/2026-12-08_charge_asymmetry_counts/charge_ratios.png`. Caches (D:\\otus_program_data\\probe_cache\\charge_asymmetry_2026-12-08\\full\\ and smoke\\): reduced pair tables and per-file reduce json.")
open(os.path.join(P, "NOTE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("ok")
