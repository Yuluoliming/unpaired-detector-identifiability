"""T4c K1 evidence: parse the state-restriction logs and the first production FSR pair."""
import datetime, glob, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k1_statecheck")
RAW = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "biased_v1", "raw")
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K1_settings_test.json")
STATES = {"443": "jpsi", "100443": "psi2s", "553": "ups1s"}
RE_CHECK = re.compile(r"CHECK events=(\d+) seed=(\d+) state=(\d+) qed=(\d+) has_target_event=(\d+) other_direct_state_events=(\d+) two_mu=(\d+)")
RE_LOW = re.compile(r"LOWMASS two_mu=(\d+) m_lt_3\.0=(\d+) \(([0-9.eE+-]+)%\) m_lt_2\.9=(\d+) \(([0-9.eE+-]+)%\) mean_m=([0-9.eE+-]+)")
RE_PHOTON = re.compile(r"PHOTONS mean=([0-9.eE+-]+)")


def parse_log(path):
    txt = open(path, errors="replace").read()
    rec = {"log": os.path.relpath(path, ROOT).replace(os.sep, "/")}
    m = RE_CHECK.search(txt)
    if m:
        rec.update(events=int(m.group(1)), seed=int(m.group(2)), state=int(m.group(3)), qed=int(m.group(4)),
                   has_target_event=int(m.group(5)), other_direct_state_events=int(m.group(6)),
                   two_mu=int(m.group(7)))
    m = re.search(r"DIRECT_TABLE\s+(.*)", txt)
    if m:
        rec["direct_counts"] = {k: int(v) for k, v in (p.split("=") for p in m.group(1).split())}
    m = re.search(r"DECAY_TABLE\s+(.*)", txt)
    if m:
        rec["decay_counts"] = {k: int(v) for k, v in (p.split("=") for p in m.group(1).split())}
    m = RE_LOW.search(txt)
    if m:
        rec["lowmass"] = {"two_mu": int(m.group(1)), "m_lt_3p0": int(m.group(2)),
                          "m_lt_3p0_frac": float(m.group(3)) / 100.0, "m_lt_2p9": int(m.group(4)),
                          "m_lt_2p9_frac": float(m.group(5)) / 100.0, "mean_m": float(m.group(6))}
    m = RE_PHOTON.search(txt)
    if m:
        rec["mean_photons_per_event"] = float(m.group(1))
    m = re.search(r"sigmaGen=([0-9.eE+-]+)", txt)
    if m:
        rec["sigma_gen_nb"] = float(m.group(1))
    return rec


def load_csv(path):
    rows = []
    bad = 0
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split(",")
        for line in fh:
            p = line.rstrip("\n").split(",")
            if len(p) != len(header):
                bad += 1
                continue
            try:
                rows.append([float(x) for x in p[1:]])
            except ValueError:
                bad += 1
    return header, np.array(rows, dtype=float), bad


def subset_block(path):
    header, a, bad = load_csv(path)
    m = a[:, header.index("m") - 1]
    w = a[:, header.index("weight") - 1]
    ng = a[:, header.index("n_fsr_gamma") - 1]
    egs = a[:, header.index("e_fsr_gamma_sum") - 1]
    sw = float(w.sum())
    return {"csv": os.path.relpath(path, ROOT).replace(os.sep, "/"), "n_rows": int(a.shape[0]),
            "n_bad_rows": bad, "m_lt_3p0": int((m < 3.0).sum()),
            "m_lt_3p0_frac": float((m < 3.0).mean()) if len(m) else 0.0,
            "m_lt_3p0_weighted_frac": float(w[m < 3.0].sum() / sw) if sw else 0.0,
            "m_lt_2p9": int((m < 2.9).sum()),
            "m_lt_2p9_frac": float((m < 2.9).mean()) if len(m) else 0.0,
            "mean_n_fsr_gamma": float(ng.mean()) if len(ng) else 0.0,
            "frac_rows_with_photon": float((ng > 0).mean()) if len(m) else 0.0,
            "mean_e_fsr_gamma_sum": float(egs.mean()) if len(egs) else 0.0,
            "m_median": float(np.median(m)) if len(m) else 0.0, "sum_w": sw}


def fsr_pair():
    by = {"nofsr": {}, "fsr": {}}
    for subset in by:
        for f in sorted(glob.glob(os.path.join(RAW, "443_" + subset, "443_%s_c0_*.csv" % subset))):
            m = re.search(r"_c0_(\d+)\.csv$", f)
            if m:
                by[subset][int(m.group(1))] = f
    common = sorted(set(by["nofsr"]) & set(by["fsr"]))
    res = {"seed_pairs_available": common, "first_complete_pair": None}
    for seed in common:
        logs = {s: os.path.join(RAW, "443_" + s, "logs", "c0_%d.log" % seed) for s in by}
        ok = all(os.path.exists(p) and "BATCH " in open(p, errors="replace").read() for p in logs.values())
        if not ok:
            continue
        res["first_complete_pair"] = {"seed": seed, "subsets": {s: subset_block(by[s][seed]) for s in by}}
        break
    return res


def main():
    doc = {"task": "T4c K1",
           "generated_at_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
           "purpose": "state restriction and same-seed FSR on/off check with the final production settings",
           "state_restriction_note": "t4c_k1_statecheck2, 10000 events per state, final production settings (bias on, FSR on); direct = mother absent or |mother id| >= 99e5 or <= 22, decay copies excluded",
           "fsr_check_note": "first completed J/psi batch of each subset with the same seed; rows are storage-filtered (both muons pT>2.5, |eta|<2.5)",
           "settings_files": sorted(os.path.relpath(p, ROOT).replace(os.sep, "/") for p in glob.glob(os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "biased_v1", "settings", "*.txt"))),
           "state_restriction": {}, "fsr_check": {}}
    for st, name in STATES.items():
        p = os.path.join(LOGDIR, "state_%s.log" % st)
        if os.path.exists(p):
            doc["state_restriction"][name] = parse_log(p)
    doc["fsr_check"] = fsr_pair()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    for name, r in doc["state_restriction"].items():
        print("%-6s events=%s has=%s other_direct=%s two_mu=%s direct=%s lowmass=%s" % (name, r.get("events"), r.get("has_target_event"), r.get("other_direct_state_events"), r.get("two_mu"), r.get("direct_counts"), r.get("lowmass")))
    fp = doc["fsr_check"].get("first_complete_pair")
    if fp:
        for s, v in fp["subsets"].items():
            print("fsr %-6s seed=%d rows=%d m<3.0=%.3f%% w=%.3f%% m<2.9=%.3f%% ngamma=%.3f frac=%.3f" % (s, fp["seed"], v["n_rows"], 100 * v["m_lt_3p0_frac"], 100 * v["m_lt_3p0_weighted_frac"], 100 * v["m_lt_2p9_frac"], v["mean_n_fsr_gamma"], v["frac_rows_with_photon"]))
    else:
        print("fsr_check: no complete same-seed pair yet")
    print("wrote", OUT)


if __name__ == "__main__":
    main()