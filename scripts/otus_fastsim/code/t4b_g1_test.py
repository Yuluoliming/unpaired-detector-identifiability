# T4b G1: QED-in-decay setting evidence + 20k control test (QED off vs on).
# Writes verify/T4b/G1_settings_test.json. CSV inputs are work/t4b_g1/jpsi_qed{off,on}.csv,
# produced by ~/t4b_work/t4b_onia_fsr_gen (code/t4b_onia_fsr_gen.cc) with seed 20261201,
# 20000 events, state 443, hadronLevelQED = 0 / 1.
import csv, hashlib, json, os, statistics, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def stats(path):
    rows = list(csv.DictReader(open(path, newline="")))
    m = sorted(float(r["m"]) for r in rows)
    n = len(m)
    ng = [int(r["n_fsr_gamma"]) for r in rows]
    eg = [float(r["e_fsr_gamma_sum"]) for r in rows]
    hist = {}
    for x in ng:
        hist[str(x)] = hist.get(str(x), 0) + 1
    return {
        "csv": os.path.relpath(path, ROOT).replace(os.sep, "/"),
        "csv_sha256": sha256(path),
        "n_rows": n,
        "m_lt_3p0": sum(1 for x in m if x < 3.0),
        "frac_m_lt_3p0": sum(1 for x in m if x < 3.0) / n,
        "m_lt_2p9": sum(1 for x in m if x < 2.9),
        "frac_m_lt_2p9": sum(1 for x in m if x < 2.9) / n,
        "m_min": m[0], "m_max": m[-1], "m_median": statistics.median(m),
        "mean_n_fsr_gamma": sum(ng) / n,
        "frac_events_with_fsr_gamma": sum(1 for x in ng if x > 0) / n,
        "n_fsr_gamma_hist": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
        "mean_e_fsr_gamma_sum": sum(eg) / n,
    }

out = {
    "task": "T4b G1",
    "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "pythia": {
        "version": "8.318",
        "install": "~/hep/pythia8 (WSL Ubuntu)",
        "source_tree": "~/hep/pythia8318",
        "binary": "~/t4b_work/t4b_onia_fsr_gen",
    },
    "generator": {
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc",
        "source_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc")),
        "base": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc",
        "base_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc")),
    },
    "setting_that_enables_radiation": {
        "name": "HadronLevel:QED",
        "default": "off",
        "doc_file": "~/hep/pythia8/share/Pythia8/xmldoc/MasterSwitches.xml",
        "doc_lines": "183-192",
        "doc_text": "Master switch for hadron-level QED radiation, including during hadron (and tau) decays. This switch only has an effect if the selected shower model allows for hadron-level QED radiation, see further documentation on the pages describing each of PYTHIA's shower models. <note>Note:</note> The current default is to have hadron-level QED radiation switched off, in order to avoid double-counting of emissions if you link to an external QED-radiation program (such as PHOTOS ...), as is the norm in many collaborations.",
    },
    "auxiliary_settings": [
        {
            "name": "TimeShower:gammaModeHad",
            "default": 1,
            "doc_file": "~/hep/pythia8/share/Pythia8/xmldoc/TimelikeShowers.xml",
            "doc_lines": "339-356",
            "doc_text": "When HadronLevel:QED = on and the simple-shower model is used, this switch determines how to handle hadron-level photon radiation. <option value=\"1\">Photon radiation only in two-body decays to a lepton pair, see above. Matrix element corrections are only applied in the case of V0 -> ll and V+- -> l nu, based on the equivalent corrections for Z and W decays.</option> <option value=\"2\">Photon radiation in all two-body hadron decays. Note: this option is mainly intended for comparisons and not for serious studies. ...",
            "used_value": 1,
            "note": "default retained",
        },
        {
            "name": "TimeShower:QEDshowerByL",
            "default": "on",
            "doc_file": "~/hep/pythia8/share/Pythia8/xmldoc/TimelikeShowers.xml",
            "doc_lines": "1049-1052",
            "doc_text": "Allow leptons to radiate photons, i.e. branchings l -> l gamma; on/off = true/false.",
            "used_value": "on",
            "note": "default retained",
        },
    ],
    "task_book_hint_not_found": {
        "hint": "ParticleDecays:allowPhotonRadiation",
        "result": "not_present_in_pythia_8.318",
        "evidence": "grep of all name= attributes in xmldoc/ParticleDecays.xml lists no such key; grep -rn allowPhotonRadiation over ~/hep/pythia8/src and include and ~/hep/pythia8318/src and include returns no hit. The effective switch is HadronLevel:QED.",
    },
    "decay_path_evidence": {
        "decay_handler": "ParticleDecays (called from HadronLevel)",
        "evidence": [
            "~/hep/pythia8318/src/HadronLevel.cc:280 and :291 call decays.decayAll(event, ...)",
            "~/hep/pythia8318/src/ParticleDecays.cc:412 bool ParticleDecays::decayAll(Event& event, double minWidth)",
            "~/hep/pythia8318/src/ParticleDecays.cc:104 doGammaRad = flag(\"HadronLevel:QED\");",
            "~/hep/pythia8318/src/ParticleDecays.cc:387-391: else if (doGammaRad) { if (timesDecPtr->showerQED(iProd[1], iProd.back(), event, mProd[0]) >= 0) checkForHadronization = true; }",
            "~/hep/pythia8318/src/SimpleTimeShower.cc:501 int SimpleTimeShower::showerQED(int i1, int i2, Event& event, double pTmax); :504 returns -1 unless exactly two decay products; :506 showerMode = mode(\"TimeShower:gammaModeHad\"); :507 leptonFinalState; :524-525 MEtype = 102 when the mother has spinType()==3 and the two leptons have opposite charge",
        ],
        "onia_spin_type": {
            "probe": "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4b_check_spin.cc",
            "values": {"443": 3, "100443": 3, "553": 3, "100553": 3},
            "note": "spinType 3 makes MEtype 102 (V0 -> ll) apply, i.e. the Z-like matrix-element correction",
            "m0_gev": {"443": 3.096920, "100443": 3.686110, "553": 9.460300, "100553": 10.023260},
        },
    },
    "control_test": {
        "seed": 20261201,
        "n_events_requested": 20000,
        "state": 443,
        "common_settings": [
            "Onia:all(3S1) = on",
            "443/100443/553/100553 : onMode = off, onIfAny = 13",
            "Random:setSeed = on, Random:seed = 20261201",
            "exactly two final muons required",
        ],
        "runs": {
            "qed_off": {"HadronLevel:QED": "off", **stats(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4b_g1/jpsi_qedoff.csv"))},
            "qed_on": {"HadronLevel:QED": "on", **stats(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4b_g1/jpsi_qedon.csv"))},
        },
        "has_state_counts": {"qed_off": 16889, "qed_on": 16893},
        "accepted_counts": {"qed_off": 16249, "qed_on": 16272},
    },
}
os.makedirs(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b"), exist_ok=True)
p = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json")
json.dump(out, open(p, "w"), indent=2)
print("wrote", p)
print(json.dumps(out["control_test"]["runs"], indent=2)[:1200])
