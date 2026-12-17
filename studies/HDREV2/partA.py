import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["PYTHONIOENCODING"] = "utf-8"
import numpy as np
import awkward as ak
import uproot

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\HDREV2"
FILES = {"B": "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root",
         "C": "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"}
M_MU = 0.1056583745
M2 = M_MU * M_MU
CHUNK = 1_000_000
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None   # smoke only
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else OUT


def mass_form1(pt1, eta1, phi1, pt2, eta2, phi2):
    E1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + M2)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + M2)
    v = 2 * M2 + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2)))
    return np.sqrt(np.clip(v, 0, None))


def mass_form2(pt1, eta1, phi1, pt2, eta2, phi2):
    E1 = np.sqrt((pt1 * np.cosh(eta1)) ** 2 + M2)
    E2 = np.sqrt((pt2 * np.cosh(eta2)) ** 2 + M2)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (E1 * E2 - dot), 0.0))


TABLES = {  # stem: (sign, lo, hi, form)
    "z": ("both", 60.0, 120.0, 1),
    "charm_os": ("os", 2.60, 4.10, 2),
    "charm_ss": ("ss", 2.60, 4.10, 2),
    "ups_os": ("os", 8.50, 11.50, 2),
    "ups_ss": ("ss", 8.90, 10.90, 2),
}
STORE = ["pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "dxy1", "dxy2", "dxyErr1", "dxyErr2"]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    counts = {}
    viol = {"q2_check": 0}
    for tag, path in FILES.items():
        t0 = time.time()
        f = uproot.open(path, handler=uproot.source.file.MemmapSource,
                        decompression_executor=uproot.ThreadPoolExecutor(2),
                        interpretation_executor=uproot.ThreadPoolExecutor(2))
        tree = f["Events"]
        n_events = int(tree.num_entries)
        stop_all = n_events if LIMIT is None else min(n_events, LIMIT)
        c = {"events": n_events, "two_muons": 0, "in_acceptance": 0,
             "rows": {k: 0 for k in ["z", "z_os", "z_ss", "charm_os", "charm_ss", "ups_os", "ups_ss"]}}
        acc = {s: {k: [] for k in STORE + ["m", "os", "q1", "run", "entry"]} for s in TABLES}
        for a in range(0, stop_all, CHUNK):
            b = min(a + CHUNK, stop_all)
            nmu = tree["nMuon"].array(entry_start=a, entry_stop=b, library="np")
            sel2 = nmu == 2
            idx = np.nonzero(sel2)[0]
            c["two_muons"] += int(idx.size)
            if idx.size == 0:
                continue
            br = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_dxy", "Muon_dxyErr", "Muon_charge"]
            arrs = tree.arrays(br + ["run"], entry_start=a, entry_stop=b, library="ak")
            mask = ak.Array(sel2)
            col = {}
            for name in br:
                x = arrs[name][mask]
                col[name] = (ak.to_numpy(x[:, 0]), ak.to_numpy(x[:, 1]))
            run = ak.to_numpy(arrs["run"])[sel2]
            entry = (idx + a).astype(np.int64)
            pt1s, pt2s = col["Muon_pt"]
            eta1s, eta2s = col["Muon_eta"]
            phi1s, phi2s = col["Muon_phi"]
            dxy1s, dxy2s = col["Muon_dxy"]
            de1s, de2s = col["Muon_dxyErr"]
            q1s, q2s = col["Muon_charge"]
            pt1 = pt1s.astype(np.float64); pt2 = pt2s.astype(np.float64)
            eta1 = eta1s.astype(np.float64); eta2 = eta2s.astype(np.float64)
            phi1 = phi1s.astype(np.float64); phi2 = phi2s.astype(np.float64)
            qq = q1s.astype(np.int64) * q2s.astype(np.int64)
            accm = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4) & (qq != 0)
            c["in_acceptance"] += int(accm.sum())
            m1 = mass_form1(pt1, eta1, phi1, pt2, eta2, phi2)
            m2 = mass_form2(pt1, eta1, phi1, pt2, eta2, phi2)
            for stem, (sign, lo, hi, form) in TABLES.items():
                m = m1 if form == 1 else m2
                sg = np.ones_like(accm) if sign == "both" else ((qq < 0) if sign == "os" else (qq > 0))
                r = accm & sg & (m >= lo) & (m < hi)
                if sign == "both":
                    r = accm & ((qq < 0) | (qq > 0)) & (m >= lo) & (m < hi)
                nr = int(r.sum())
                c["rows"][stem] += nr
                if stem == "z":
                    c["rows"]["z_os"] += int((r & (qq < 0)).sum())
                    c["rows"]["z_ss"] += int((r & (qq > 0)).sum())
                # in-pass q2 check
                if sign == "ss" or (sign == "both"):
                    pass
                q1r = q1s[r].astype(np.int64); q2r = q2s[r].astype(np.int64)
                if sign == "ss":
                    viol["q2_check"] += int((q2r != q1r).sum())
                elif sign == "os":
                    viol["q2_check"] += int((q2r != -q1r).sum())
                else:
                    osr = (qq[r] < 0)
                    viol["q2_check"] += int((osr & (q2r != -q1r)).sum() + ((~osr) & (q2r != q1r)).sum())
                viol["q2_check"] += int((np.abs(q1r) != 1).sum())
                d = acc[stem]
                d["m"].append(m[r])
                if stem == "z":
                    d["os"].append((qq < 0)[r])
                for k, v in zip(STORE, [pt1s, eta1s, phi1s, pt2s, eta2s, phi2s, dxy1s, dxy2s, de1s, de2s]):
                    d[k].append(v[r])
                d["q1"].append(q1s[r].astype(np.int8))
                d["run"].append(run[r].astype(np.int32))
                d["entry"].append(entry[r])
            print(tag, b, "/", stop_all, "%.0fs" % (time.time() - t0), flush=True)
        for stem in TABLES:
            d = acc[stem]
            out = {"m": np.concatenate(d["m"]).astype(np.float64) if d["m"] else np.zeros(0)}
            if stem == "z":
                out["os"] = np.concatenate(d["os"]) if d["os"] else np.zeros(0, bool)
            for k in ["pt1", "eta1", "phi1", "pt2", "eta2", "phi2"]:
                out[k] = np.concatenate(d[k]).astype(np.float32) if d[k] else np.zeros(0, np.float32)
            out["q1"] = np.concatenate(d["q1"]) if d["q1"] else np.zeros(0, np.int8)
            for k in ["dxy1", "dxy2", "dxyErr1", "dxyErr2"]:
                out[k] = np.concatenate(d[k]).astype(np.float32) if d[k] else np.zeros(0, np.float32)
            out["run"] = np.concatenate(d["run"]) if d["run"] else np.zeros(0, np.int32)
            out["entry"] = np.concatenate(d["entry"]) if d["entry"] else np.zeros(0, np.int64)
            np.savez(os.path.join(OUTDIR, "A_%s_%s.npz" % (stem, tag)), **out)
        counts[tag] = c
        print(tag, "done", "%.0fs" % (time.time() - t0), json.dumps(c), flush=True)
    with open(os.path.join(OUTDIR, "A_counts.json"), "w") as fh:
        json.dump(counts, fh, indent=1)
    print("q2 violations in pass:", viol, flush=True)


if __name__ == "__main__":
    t = time.time()
    main()
    print("PART A wall time %.0f s" % (time.time() - t))
