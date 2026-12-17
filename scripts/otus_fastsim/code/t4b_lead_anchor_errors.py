# -*- coding: utf-8 -*-
"""Lead cross-check: per-cell anchor uncertainties from dimuon_anchor summary.json.

Needed because anchors_jpsi_v1.csv has NO mu_err column (only sigma_err_MeV), so the
G4 'ratio to anchor error' must take the peak-position error from
results/anchoring/summary.json -> regions.<region>.slices[].fit.mu_err.
"""
import hashlib
import json
from pathlib import Path

SUMMARY = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"
CSV = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\tables\anchors_jpsi_v1.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


s = json.loads(Path(SUMMARY).read_text(encoding="utf-8"))
print("top keys:", list(s.keys())[:20])
regions = s.get("regions", {})
print("regions:", list(regions.keys()))
out = {
    "generated_at_utc": None,
    "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_lead_anchor_errors.py",
    "summary_json": {"path": SUMMARY, "sha256": sha(SUMMARY)},
    "anchors_csv": {"path": CSV, "sha256": sha(CSV)},
    "regions": {},
}
for reg, rv in regions.items():
    print(reg, "keys:", list(rv.keys())[:10] if isinstance(rv, dict) else type(rv))
    slices = rv.get("slices", []) if isinstance(rv, dict) else []
    rows = []
    for sl in slices:
        fit = sl.get("fit") or {}
        if not fit:
            continue
        mu = fit.get("mu"); mue = fit.get("mu_err"); sig = fit.get("sigma"); sige = fit.get("sigma_err")
        rows.append({
            "ieta": sl.get("ieta"), "ipt": sl.get("ipt"),
            "abseta": sl.get("abseta_lo") if "abseta_lo" in sl else sl.get("abseta"),
            "apt": sl.get("apt_lo") if "apt_lo" in sl else sl.get("apt"),
            "mu": mu, "mu_err": mue,
            "sigma": sig, "sigma_err": sige,
            "rel_mu_err": (mue / mu) if (mu and mue) else None,
            "rel_sigma_err": (sige / sig) if (sig and sige) else None,
            "n_window": fit.get("n_window") or sl.get("n_window"),
        })
    out["regions"][reg] = {"n_slices": len(slices), "rows": rows}
    print(reg, "rows with fit:", len(rows))
    if rows:
        print("  first:", json.dumps(rows[0], ensure_ascii=False)[:300])

Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b").mkdir(parents=True, exist_ok=True)
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/lead_anchor_errors.json")
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote", p, p.stat().st_size, "B")
