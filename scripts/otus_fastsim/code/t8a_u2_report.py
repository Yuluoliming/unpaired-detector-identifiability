# -*- coding: utf-8 -*-
"""T8a U2: build verify/T8a/U2_generation.json from plan.json and per-sample manifests.

Numbers are traceable: every value is copied from work/priors/fsr_v2/plan.json,
work/priors/fsr_v2/manifest_<sample>.json or measured from the batch files.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSRDIR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2")
RAWDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2", "raw")
LOGDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2", "logs")
PLAN_PATH = os.path.join(FSRDIR, "plan.json")


def json_safe(obj):
    """Recursively replace non-finite floats by None so the JSON is standards-compliant."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float):
        import math
        return obj if math.isfinite(obj) else None
    return obj


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_driver():
    out = {}
    p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2", "driver.log")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            for tag in ("DRIVER_START", "DRIVER_END"):
                if line.startswith(tag):
                    out[tag] = line.split(None, 1)[1].strip() if " " in line else ""
    return out


def driver_elapsed(driver):
    """Elapsed wall clock of the production driver (start -> end), in seconds."""
    if "DRIVER_START" not in driver or "DRIVER_END" not in driver:
        return None
    try:
        t0 = datetime.fromisoformat(driver["DRIVER_START"])
        t1 = datetime.fromisoformat(driver["DRIVER_END"])
    except ValueError:
        return None
    return (t1 - t0).total_seconds()


def done_batches(sample):
    """Count completed batches of this sample, restricted to the planned csv paths."""
    n = 0
    for ch in sample["chain_list"]:
        for b in ch["batches"]:
            if os.path.exists(os.path.join(ROOT, b["csv"] + ".done")):
                n += 1
    return n


def dir_bytes(p):
    if not os.path.isdir(p):
        return 0
    total = 0
    for base, _, files in os.walk(p):
        for f in files:
            total += os.path.getsize(os.path.join(base, f))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U2_generation.json"))
    a = ap.parse_args()
    plan = json.load(open(PLAN_PATH, encoding="utf-8"))
    driver = parse_driver()
    out = {
        "meta": {
            "task": "T8a U2 (FSR kernel samples)",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_u2_report.py",
            "plan_json": "D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json",
            "plan_written_before_generation": plan.get("written_before_generation"),
            "pythia": plan.get("pythia"),
            "binary": plan.get("binary"),
            "batch_size": plan.get("batch_size"),
            "total_events_planned": plan.get("total_events"),
            "total_batches_planned": plan.get("total_batches"),
            "max_concurrency": plan.get("max_concurrency"),
            "seed_rule": plan.get("rules"),
            "seed_bases": plan.get("seed_bases"),
            "state_index": plan.get("state_index"),
            "driver": driver,
            "driver_elapsed_s": driver_elapsed(driver),
            "anomaly_definition": ("anomaly = the pre-radiation mu+mu- pair cannot be uniquely determined "
                                   "(no_pair / multi_pair / charge / momentum / nonfinite); multi_hard (a second "
                                   "hard-produced onium in the event) is NOT an anomaly: the event is kept with "
                                   "n_hard_cand=2 and counted separately (Lead ruling, m00230/m00244)"),
            "wall_clock_semantics": ("per-sample wall_clock_s is the sum of batch wall times over all "
                                     "chains (total compute time, not elapsed); the elapsed production wall "
                                     "clock is meta.driver_elapsed_s / totals.elapsed_wall_s"),
            "z_deviation": ("sample (d) Z uses HadronLevel:QED=on, the only non-default setting beyond "
                            "WeakSingleBoson:ffbar2gmZ=on, 23:onMode=off, 23:onIfAny=13, "
                            "PhaseSpace:mHatMin=50, PhaseSpace:mHatMax=150; without it the post-radiation pair "
                            "would equal the pre-radiation pair and U3 item 5 could not exist (Lead ruling m00244)"),
        },
        "samples": {},
        "totals": {},
        "status": {},
    }
    tot = {"events_requested": 0, "events_generated": 0, "events_stored": 0,
           "anomaly": 0, "multi_hard": 0, "npz_bytes": 0}
    for s in plan["samples"]:
        name = s["name"]
        man_p = os.path.join(FSRDIR, "manifest_%s.json" % name)
        npz_p = os.path.join(FSRDIR, name + "_fsr_v2.npz")
        nb_done = done_batches(s)
        nb_plan = sum(len(c["batches"]) for c in s["chain_list"])  # plan stores batches per chain
        e = {
            "group": s["group"], "state": s["state"], "physics": s["physics"],
            "qed": s["qed"], "chains": s["chains"], "events_per_chain": s["events_per_chain"],
            "batch_size": s["batch_size"], "n_batches_planned": nb_plan,
            "n_events_planned": s["n_events"],
            "batches_done": int(nb_done),
            "batches_done_frac": float(nb_done) / nb_plan if nb_plan else 0.0,
            "settings_file": s["settings"], "settings_sha256": s["settings_sha256"],
            "seed_min": min(b["seed"] for c in s["chain_list"] for b in c["batches"]),
            "seed_max": max(b["seed"] for c in s["chain_list"] for b in c["batches"]),
            "n_seeds": sum(len(c["batches"]) for c in s["chain_list"]),
        }
        if os.path.exists(man_p) and os.path.exists(npz_p):
            m = json.load(open(man_p, encoding="utf-8"))
            keep = ("events_requested", "events_generated", "events_stored", "counters",
                    "anomaly_counts", "anomaly_ratio", "multi_hard_count", "multi_hard_ratio",
                    "sumw", "sumw2", "mean_weight", "sigmaGen", "sigmaErr", "wall_clock_s",
                    "wall_clock_h", "pt_bins_edges", "pt_bin_counts", "pt_bin_sumw",
                    "pt_bin_neff", "validation", "note", "created")
            for k in keep:
                if k in m:
                    e[k] = m[k]
            e["npz"] = {"path": os.path.relpath(npz_p, ROOT).replace(os.sep, "/"),
                        "abs_path": npz_p, "size_bytes": os.path.getsize(npz_p),
                        "sha256": sha256_file(npz_p)}
            e["manifest"] = {"path": os.path.relpath(man_p, ROOT).replace(os.sep, "/"),
                             "sha256": sha256_file(man_p)}
            e["status"] = "complete"
            tot["events_requested"] += m.get("events_requested", 0)
            tot["events_generated"] += m.get("events_generated", 0)
            tot["events_stored"] += m.get("events_stored", 0)
            tot["anomaly"] += sum(m.get("anomaly_counts", {}).values())
            tot["multi_hard"] += m.get("multi_hard_count", 0)
            tot["npz_bytes"] += os.path.getsize(npz_p)
        else:
            e["status"] = "pending" if nb_done < nb_plan else "merged_missing"
        out["samples"][name] = e
    out["totals"] = {
        "events_requested": tot["events_requested"],
        "events_generated": tot["events_generated"],
        "events_stored": tot["events_stored"],
        "anomaly_total": tot["anomaly"],
        "anomaly_ratio": (float(tot["anomaly"]) / tot["events_stored"]) if tot["events_stored"] else None,
        "multi_hard_total": tot["multi_hard"],
        "multi_hard_ratio": (float(tot["multi_hard"]) / tot["events_stored"]) if tot["events_stored"] else None,
        "npz_bytes": tot["npz_bytes"],
        "raw_csv_bytes": dir_bytes(RAWDIR),
        "elapsed_wall_s": driver_elapsed(driver),
        "elapsed_wall_h": (driver_elapsed(driver) / 3600.0) if driver_elapsed(driver) else None,
        "samples_complete": sorted([n for n, e in out["samples"].items() if e["status"] == "complete"]),
        "samples_pending": sorted([n for n, e in out["samples"].items() if e["status"] != "complete"]),
    }
    out["status"] = {"all_complete": not out["totals"]["samples_pending"],
                     "blocked": [], "notes": []}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(json_safe(out), f, ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps({k: out["samples"][k]["status"] for k in out["samples"]}, indent=0))
    print("totals", {k: v for k, v in out["totals"].items() if k not in ("samples_complete",)})
    print("wrote", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
