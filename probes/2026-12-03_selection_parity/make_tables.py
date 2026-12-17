# -*- coding: utf-8 -*-
"""Writes parity_Z.csv and parity_Jpsi.csv (read-only investigation of 2026-12-03; no kernel pass, no fit).

Every `where` was opened and read; paths are relative to the project root.  Line numbers are those of the files as
they stand on 2026-12-03.  Usage: python make_tables.py
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["id", "step", "data_variable", "data_value", "data_where", "model_variable", "model_value", "model_where",
        "parity", "note"]

MP = "scripts/dimuon_anchor/code/make_pairs.py"
BL = "probes/2026-11-29_background_layer/bg_layer.py"
CELLS = "src/otus_fastsim/anchors/cells.py"
GG = "task_book/G3_payload/g3fit3_gpu.py"
KB = "probes/2026-11-29_fit_library/kbackend.py"
FSH = "studies/FSH2/fsh2.py"
ZGEN = "task_book/ZTG1r_payload/z_pythia_v3.cc"
ZSET = "task_book/ZTG1r_payload/z_8tev_fast.txt"
JGEN = "task_book/JPG2_payload/jpsi_gun_v2.cc"
JRUN = "task_book/JPG2_payload/run_jpg2.sh"
KP5 = "probes/2026-11-29_fit_library/kpool_v5.py"
KV5 = "probes/2026-11-29_fit_library/kv5.py"
JW = "probes/2026-11-28_jpsi_weights/jpsi_weights.py"
JW2 = "probes/2026-11-28_jpsi_weights/jpsi_weights_v2.py"
WP = "probes/2026-11-27_jpsi_weighting/weight_probe.py"
ZUW = "probes/2026-11-29_fit_library/zuw.py"
ZW3 = "probes/2026-11-28_z_weights/z_weights_v3.py"
ZABS = "probes/2026-11-28_z_weights/z_u_absorption_check.py"

common = [
    ("acc_pt", "muon pT acceptance",
     "reco Muon_pt (NanoAOD)", "pT > 3.5 GeV, each muon, strict",
     MP + " -> main -> l.32 PT_MIN, l.116 keep; again " + CELLS + " -> assign l.119-120; called at " + BL + " -> data_hists l.108",
     "(a) generator pT after FSR; (b) corrected reco pT after kernel and layer",
     "(a) pT > 3.5 at generation; (b) pT > 3.5 after kernel",
     "(a) {GEN}; (b) " + GG + " -> chunk_entries l.187 (pt_min from setup l.48); pool built from files that already passed (a)",
     "partly", "two cuts in the model (generator, then reco); data has the reco cut only. Pairs whose generator muon is below 3.5 but whose "
     "reco muon is above are missing from the pool. Estimate: pT edge 3.5 is far below every fitted cell (pbar >= 10.5 for J, >= 15 for Z), negligible."),
    ("acc_eta", "muon |eta| acceptance",
     "reco Muon_eta", "|eta| < 2.4, each muon",
     MP + " -> main -> l.33 ETA_MAX, l.116; " + CELLS + " -> assign l.121-122",
     "(a) generator eta after FSR; (b) kernel eta_reco",
     "(a) |eta| < 2.4 at generation; (b) |eta_reco| < 2.4",
     "(a) {GEN_ETA}; (b) " + GG + " -> chunk_entries l.181-182 (a1, a2 from eta_r), l.187",
     "partly", "same structure as acc_pt. Pairs with generator |eta| > 2.4 that migrate in are missing. Estimate: muon density at the edge x eta "
     "resolution (about 1e-3 of the pairs of the outer |eta| row, no stored number); pair mass moments move by less than that fraction of their "
     "shift. Not measured."),
    ("two_mu", "exactly two muons",
     "nMuon = number of ALL muons of the event in the NanoAOD collection (before any pT/eta cut)", "nMuon == 2",
     MP + " -> main l.105, l.163 (stored); " + BL + " -> data_hists l.102; weight side " + WP + " -> load_data l.77, probes/2026-11-28_z_weights/z_weights.py l.146",
     "{TWO_MU_VAR}", "{TWO_MU_VAL}", "{TWO_MU_WHERE}",
     "differs", "the event-level count has no model counterpart: the model has no extra muons by construction. The share of true signal pairs that "
     "the data rule drops (events with a third reco muon) is not measured; docs record only that the rule keeps about 35 per cent of ALL pairs "
     "(paper/notes/engineering_report/chapters/E11 l.198, a draft, first shard)."),
    ("quality", "muon identification, isolation, vertex, trigger bit",
     "none", "none: the file has branches nMuon, Muon_pt/eta/phi/mass/charge only",
     MP + " -> main l.100 (branches read)",
     "reco efficiency of the kernel", "none; the kernel carries no efficiency. A pair is dropped when pt_reco <= 0, r <= -1.5 or rp <= -1",
     GG + " -> make_chunk l.124-126; chunk_entries l.177 (good), l.191 (ok = good[:n] & good[n:] & row >= 0)",
     "differs", "dropped-by-kernel share has no data counterpart and no stored number found (searched kbackend*.json, ktheta*.json). "
     "Efficiency is carried by the weights (U on Z, T1 on J) and by the free per-cell yield."),
    ("sign", "opposite / same sign",
     "Muon_charge product", "OS file: q1*q2 < 0 (dimuon_pairs_v1); SS file: > 0 (dimuon_pairs_ss_v1)",
     MP + " -> main l.137-140; read at " + BL + " -> data_hists l.98",
     "charges of the two generated muons", "always opposite; there is no same-sign model",
     "{SIGN_WHERE}",
     "same", "the same-sign template is used only as the background shape on the data side (bg_layer / bg_like), not as a model selection."),
    ("cell", "cell assignment: |eta| row and pT column",
     "reco: abseta_bar = mean(|eta1|,|eta2|); pbar_t = mean(pt1,pt2); edges ETA 0,.6,1.2,1.8,2.4; PT 3.5,5,8,15,40,200; cell = ieta*5+ipt",
     "half-open bins, uncorrected measured pT and eta",
     CELLS + " -> assign l.114-130 (edges l.52-53); called " + BL + " -> data_hists l.108",
     "reco after kernel: abar = mean(|eta_reco|) (kernel eta, not corrected); pbar = mean of the corrected pT p1,p2 (theta-dependent)",
     "same edges, half-open (searchsorted right)",
     GG + " -> chunk_entries l.176-189; row from lut l.190; grid constants setup l.45-48",
     "same", "same definition; the model's pbar moves with theta by design (that is how fw(theta) responds). {CELL_EXTRA}"),
    ("phi", "phi used by the correction layer and by any binning",
     "reco phi appears only in the pair mass and (weights) dphi", "no phi binning in stage 1",
     BL + " -> data_hists l.103-117 (no phi); " + MP + " l.143-145",
     "(a) layer: generator phi after a uniform random rotation (cos, sin in the shift); (b) 12 phi bins j on the RECO phi of the positive muon, summed out; (c) pair mass uses kernel phi_reco",
     "(a) cos(ph), sin(ph) of generator phi; (b) j = floor((phi_r+pi)/(2pi/12)); (c) cdphi = cos(phi_r1 - phi_r2)",
     GG + " -> make_chunk l.119 (rotation), l.133 (j), l.139 (cdphi); chunk_entries l.173-175 (shift), l.192 (b), kbackend l.69 (row = b // per sums j and class out)",
     "differs", "by design: the layer is a function of the true phi; the model sample is made azimuthally uniform by the random rotation (and eta is reflected at random, l.118), "
     "the data are not. phi bins never enter the window sums of the fit. Not a selection difference; listed for completeness."),
    ("mass_var", "mass variable",
     "m = sqrt(max(E^2 - p^2, 1e-8)) from Muon_pt, eta, phi, Muon_mass of the two reco muons; no FSR photon recovered",
     "invariant mass of the two muons",
     MP + " -> main l.126-145; read as d['m'] at " + BL + " -> data_hists l.101",
     "m from corrected pT p1,p2, kernel eta_reco, kernel phi_reco, constant muon mass; no photon (QED on in the generators)",
     "invariant mass of the two reco muons; sqrt(clamp(.., min=0))",
     GG + " -> chunk_entries l.194-198 (M_MU = " + FSH + " l.78)",
     "same", "same variable. The generator column m (post-FSR pair mass, no detector) is used only for the pre-cut below."),
    ("qv", "charge statistic qv: definition and sign",
     "qv = 1/pT(mu+) - 1/pT(mu-) with reco pT: i1 - i2 if q1 > 0 else i2 - i1; q = Muon_charge",
     "sign = charge",
     BL + " -> data_hists l.111-112; q1 from " + MP + " l.113, l.152",
     "qv = 1/p1 - 1/p2 if the first muon is positive else 1/p2 - 1/p1, p = corrected reco pT; pos1 = q[:n] > 0 on the pool q",
     "same formula",
     KB + " -> model_cell_sums l.71; " + GG + " -> make_chunk l.131 (pos1), chunk_sums l.213. {QV_SIGN}",
     "same", "sign convention checked on the code path of each pool. {QV_EXTRA}"),
]

Z_ONLY = [
    ("trig_z", "trigger / softer-muon threshold (Z)",
     "reco: no cut in the pair files; the trigger acts physically (record: a step at 8 GeV on the softer muon, no data below)",
     "none applied by the analysis",
     BL + " -> SETUP['Z']['steps'] = None l.62-63; data_hists l.105 (skipped)",
     "NOMINAL: none (Z pool carries no weight). Systematic row only: U table on GENERATOR softer/harder pT, 0 below 8 GeV",
     "weights=None for Z; U = 0 for generator softer pT < 8 (46,577 of 12,046,333 pool pairs, 0.39 per cent)",
     KB + " -> model_cell_sums l.49-51 (weights = None if res == 'Z'); " + BL + " -> pools l.160-164 (no Z weight); systematic row " + ZUW + " -> u_of l.58-65, applied l.113",
     "differs", "nominal model keeps pairs with a softer muon below 8 GeV at weight 1; data has none. Measured (zuw.json): the full U x T x A weight moves the "
     "window mean by at most 6.61 MeV (cell 19), U alone (ATU minus AT) by at most 2.0 MeV (cell 19; 1.8 in cell 14), fw by at most 0.15 per cent, against the mean-row "
     "floor of 90.66 MeV (kfit.py l.64)."),
    ("z_u30", "Z weight U: 30 GeV boundary",
     "U fitted free for softer-muon bins whose lower edge is below p_free = 30, fixed to 1 at and above; fitted THROUGH the kernel against data reco pairs (window 81-101)",
     "30 GeV (25 as cross-check)",
     ZW3 + " -> data() l.163-175 (Z2.kernel_pairs, Z2.data_pairs l.164, Tables3 l.175); " + ZABS + " -> kernel_pairs l.78-92 (variables after chunk_entries)",
     "U evaluated on GENERATOR (post-FSR) softer and harder pT of the pool row",
     "lower bin edge >= p_free -> 1",
     ZUW + " -> u_of l.58-65, called l.110-113",
     "partly", "the table is fitted through the kernel (reco-level bins) but evaluated on generator variables, so the resolution is inside the fit, not in the application. "
     "Only a systematic row; not in the nominal model. Estimate of rows within one resolution (about 2 per cent) of 30 GeV: weight in the table is flat (1 above), so effect is the table slope at 25-30 GeV, "
     "recorded as 0.20 (a_g0) and 0.175 (eps_g0) statistical errors (kubound.py, CLAUDE.md record 11-29)."),
    ("z_cls", "Z charge classes split at 30 GeV (softer muon)",
     "high class = softer muon >= 30 GeV", "30 GeV",
     "not found in the fit code; only in probes/2026-11-28_z_weights/z_weights_v3.py docstring l.4-6 and the weight probes",
     "the fit uses one qv per cell; the four eta classes N_CLS['Z'] = 4 are summed out",
     "no pT split",
     FSH + " l.101 N_CLS; " + KB + " l.69 (row = b // per sums classes out)",
     "not-applicable", "searched kfit.py, kbackend.py, kjoint.py, g3fit3_gpu.py, bg_layer.py, bg_like.py: no pT-class split of qv. The statistic of the 12-parameter fit is per cell only."),
    ("z_gen", "generator-level pre-selection (Z)",
     "-", "-",
     "-",
     "Pythia Z/gamma* with mHat in [50,150] (pre-FSR boson mass); muons pT > 3.5 and |eta| < 2.4 after FSR; MPI and hadronisation off; 8 TeV",
     "no cut on the generator pair mass; the pool is the part_* files (24 used)",
     ZSET + "; " + ZGEN + " l.51-54 (decay), l.65 (selection); " + BL + " -> pools l.160",
     "differs", "reco mass range 60-120 is far inside mHat; pairs with a generator muon outside the 3.5/2.4 box but a reco muon inside are missing (see acc_pt, acc_eta)."),
    ("z_win", "mass window, control bands, bins (Z)",
     "window [81,101); bins 1 GeV on [60,120); control [60,76) and [106,120)", "bin index by searchsorted on reco m, clipped",
     BL + " -> SETUP l.62-63; masks l.78-85; data_hists l.102, l.110",
     "same numbers; continuous kernel mass", "mass >= 81 and < 101; range edges[0] <= mass < edges[-1]",
     KB + " -> model_cell_sums l.68-70",
     "same", "bin edges coincide with the window edges, so the binned data sums and the continuous model cut select the same pairs."),
    ("z_wt", "weights (Z): variables",
     "A, T, U are fitted to data reco pairs (OS minus k x SS): pair pT, |y|, softer/harder pT",
     "reco, through the kernel for T and U",
     ZW3 + " -> data() l.163-175",
     "A: Born (pre-radiation) muons in the Collins-Soper frame, boson pT and y; T: post-FSR pair pT and |y| (cols 1, 2); U: post-FSR softer/harder pT",
     "generator-level variables, all of them",
     ZUW + " -> l.98-113",
     "partly", "nominal model unweighted (see trig_z); weighted version is a systematic row. A uses the Born-level leptons, which no reco quantity of the data matches; "
     "the A tables come from published measurements (ATLAS), not from these data. Measured: A alone moves the window mean by at most 1.5 MeV, A x T x U by at most 6.6 MeV."),
]

J_ONLY = [
    ("trig_j", "trigger steps (J/psi)",
     "reco: softer muon pT >= 8 GeV and harder >= 13 GeV", "8 / 13 GeV, on reco pT",
     BL + " -> SETUP['J']['steps'] l.65; data_hists l.105-107",
     "GENERATOR (post-FSR) softer >= 8 and harder >= 13 as ZERO WEIGHT; plus a generator-level pre-cut of the pool (>= 7.5 / 12.5). NO cut after the kernel",
     "gen pT >= 8 / 13 via weights; pre-cut 7.5 / 12.5",
     KV5 + " -> weights_v5 l.55 (m8 = W1.above), l.63 (w[~m8] = 0); " + JW + " -> above l.95-96; " + KP5 + " -> LO_CUT l.67, one_file l.84; "
     + GG + " -> chunk_entries l.187-189 and " + KB + " l.68-70 contain no cut at 8 / 13",
     "differs", "MEASURED (probes/2026-12-03_jpsi_step_after_kernel/NOTE.md): cutting on the smeared pT instead raises the window mean by +0.10 to +4.84 MeV "
     "(cells 3, 8, 13, 18: 0.1-0.6; cells 2, 7, 12, 17: 1.0-4.8), the variance by +0.02 to +2.85 per cent, fw by <= 0.10 per cent, charge by <= 2e-5; "
     "2.4-5.9 per cent of each cell's weight migrates across the steps; kernel pT resolution 1.45-2.4 per cent. Fit effect (not in the adopted fit): a_g1 +1.3 to +1.5 sigma."),
    ("j_gen", "generator-level pre-selection (J/psi): mass band, gen cell, ONIA cells",
     "reco mass range 2.60-3.55 on the pair files", "range edges 2.60, 3.55",
     BL + " -> SETUP['J'] l.64; data_hists l.102",
     "generator (post-FSR, no detector) pair mass in [2.60, 3.55); generator cell (mean pT, mean |eta| of the generator muons) must be one of the 12 ONIA cells; the kernel then applies the window to the smeared mass",
     "m in [2.60,3.55); cell in (1,2,3,6,7,8,11,12,13,16,17,18)",
     KP5 + " -> MWIN l.66, one_file l.84, l.87 (ok = np.isin(d['cell'], ONIA)) with " + WP + " -> derived l.59-65 (grid.assign on generator muons)",
     "differs", "pool pre-cuts on generator quantities (mass, gen cell) have no data counterpart; the data use reco mass and reco cell. The mass band is MEASURED to matter at the window "
     "(kpool_v5.py docstring l.14-23: cutting the generator mass at the window moves the mean by +0.16 to +0.35 MeV, variance -1 to -2 per cent), but the adopted band 2.60-3.55 lies "
     "0.10 GeV (3+ sigma, sigma = 30 MeV) outside the control bins 2.70-3.50. Gen-cell pre-cut: only the pbar = 40 edge can lose pairs "
     "(ONIA excludes ipt 4); estimate 5e-4 of cell-3 weight (density ~ pT^-5.4, resolution 1.2-2 per cent), from the arguments in NOTE.md; not measured."),
    ("j_win", "mass window, control bands, bins (J/psi)",
     "window [2.95,3.25); bins 0.01 on [2.60,3.55); control [2.70,2.90) and [3.30,3.50)", "bin index by searchsorted on reco m",
     BL + " -> SETUP l.64-65; masks l.78-85; data_hists l.110",
     "same numbers on the smeared mass", "mass >= 2.95 and < 3.25; range edges[0] <= mass < edges[-1]",
     KB + " -> model_cell_sums l.68-70",
     "same", "edges coincide."),
    ("j_wt", "weights (J/psi): variables and where they were fitted",
     "T1(softer, harder, |y|), T2(dphi, |eta_hi|), spectrum S: fitted to data reco pairs above the steps (window minus sideband halves, dphi rescaled by mass)",
     "reco variables, no kernel in the fit",
     WP + " -> derived l.59-65, load_data l.68-87; " + JW2 + " -> rake l.62-69 (M['mass'] = generator mass, window 2.95-3.25 on it)",
     "base spectrum on pt_pre, |y|_pre (J/psi before decay, no reco counterpart); T1, T2 on GENERATOR post-FSR softer/harder pT, |y|, dphi, |eta_hi|",
     "generator variables; the window for the fit is applied to the GENERATOR mass",
     KV5 + " -> weights_v5 l.53-64; " + KP5 + " -> weight_inputs l.70-74",
     "differs", "the fit matches a generator-level model to reco data without the kernel; resolution is absorbed into T1/T2 and into the extrapolation below the steps "
     "(W1 and W2 differ by 5-21 per cent in the mean shift, NOTE 2026-12-03). Measured: swapping the old (step4) weights for v5 moves the window mean by <= 0.10 MeV, "
     "variance by <= 1.9 per cent (kjv5); T2 on/off moves it by <= 0.025 MeV (weights NOTE l.105). The closure through the kernel was checked with fake data from the model itself "
     "(known answer, line 0.32 sigma), not with real data."),
]

REPL = {
    "Z": {
        "GEN": ZGEN + " l.29, l.65 (generator pT > 3.5 after FSR; default 3.5 used)",
        "GEN_ETA": ZGEN + " l.30, l.65 (generator |eta| < 2.4 after FSR)",
        "TWO_MU_VAR": "events with a Z -> mu mu decay only; no other muon in the event (MPI, hadronisation off)",
        "TWO_MU_VAL": "always two muons",
        "TWO_MU_WHERE": ZGEN + " l.51-55; " + ZSET,
        "SIGN_WHERE": ZGEN + " l.51 (id1 != id2 required)",
        "CELL_EXTRA": "No generator-cell pre-cut for Z (pool = all part_* rows).",
        "QV_SIGN": "Z pool charge = charge: " + ZGEN + " l.69, l.71 (a.id()>0 ? -1 : 1), read " + BL + " -> pools l.163 cat(6,10); Z is not charge-swapped (" + FSH + " l.252)",
        "QV_EXTRA": "Verified: ZTG1-r writes the charge, ZTG1 (not used) wrote minus the charge; bg_layer.py l.160 reads ZTG1-r.",
    },
    "J": {
        "GEN": JGEN + " l.83-84 with args 3.5 2.4 from " + JRUN + " l.18 (generator pT > 3.5 after FSR; the code default is 2.5 / 2.5, l.33-34)",
        "GEN_ETA": JGEN + " l.83-84, args from " + JRUN + " l.18 (|eta| < 2.4)",
        "TWO_MU_VAR": "gun: the inserted J/psi must end in exactly two final-state muons",
        "TWO_MU_VAL": "nmu == 2",
        "TWO_MU_WHERE": JGEN + " l.66-70",
        "SIGN_WHERE": JGEN + " l.66-70 (two final muons of a J/psi decay)",
        "CELL_EXTRA": "J model: the pool is additionally cut on the GENERATOR cell (kpool_v5.py l.87), see j_gen.",
        "QV_SIGN": "J files store minus the charge (" + JGEN + " l.86-87, id>0 -> +1) and every reader negates: " + KP5 + " l.81, " + JW + " l.78, probes/2026-11-29_fit_library/kpool_compare.py l.73; "
                   "the J pool is also charge-swapped at random per pair (" + GG + " l.120-121; " + FSH + " l.252 True), so the sign of qv is random relative to the generator",
        "QV_EXTRA": "Verified on all three J readers (adopted JPG2 pool via kpool_dump -> one_file l.81; cached pool via jpsi_weights.load l.78).",
    },
}


def fill(row, res):
    out = []
    for v in row:
        for k, r in REPL[res].items():
            v = v.replace("{" + k + "}", r)
        out.append(v)
    return out


def main():
    for res, extra, fn in (("Z", Z_ONLY, "parity_Z.csv"), ("J", J_ONLY, "parity_Jpsi.csv")):
        rows = [fill(r, res) for r in common] + [fill(r, res) for r in extra]
        with open(os.path.join(HERE, fn), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(COLS)
            w.writerows(rows)
        print(fn, len(rows), "rows")


if __name__ == "__main__":
    main()
