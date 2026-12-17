"""Fix the five artifact/paper conflicts confirmed by Auditor B and my recount.

1. two_by_two.json: its table was counted with the log band (22/20/29/23) while its
   own verdict and the paper use the declared band (22/22/30/24).
2. seed_scatter.json: per-cell SD stored as 0.0407, but the SD of the ratios is
   0.0303 (SD of the log ratios is 0.0329); 0.0407 matches neither.
3. samesign_verdict.json: the `quotable` string still says 75.2% / S/B 3.0, from an
   earlier model, while its own final_fit gives 76.81/76.28 and S/B 3.31/3.22.
4. budget.json: the 22/36 entry cites results/ml/hist_validation.json, which is the
   v7 artifact (29/36), not the delivered v10 closure.
5. paper: "18 of the 36 cells disagree" -> 16; "4.1%" seed scatter -> 3.0%.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAND = 0.10


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return {(reg, r["ieta"], r["ipt"]): r["ratio"]
            for reg in ("jpsi", "psi2s", "ups1s")
            for r in d["regions"].get(reg, {}).get("rows", [])}


def cnt(path):
    r = rows(path)
    return sum(1 for v in r.values() if abs(v - 1.0) <= BAND), len(r)


# --- 1. two_by_two -----------------------------------------------------------
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_by_two.json"
d = json.loads(p.read_text(encoding="utf-8"))
ARMS = {
    "data/all": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
    "prior/all": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json",
    "data/train->test": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json",
    "prior/train->test": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json",
}
new_table = {}
for k, f in ARMS.items():
    n_ok, n = cnt(f)
    new_table[k] = {"pass": n_ok, "n": n, "frac": n_ok / n}
d["table"] = new_table
d["convention"] = "|ratio - 1| <= 0.10"
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("two_by_two:", {k: v["pass"] for k, v in new_table.items()})

# --- 2. seed scatter ---------------------------------------------------------
import numpy as np  # noqa: E402

S = [rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),
     rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json"),
     rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json")]
keys = sorted(set(S[0]) & set(S[1]) & set(S[2]))
arr = np.array([[v[k] for k in keys] for v in S])
sd_ratio = float(np.median(np.std(arr, axis=0, ddof=1)))
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json"
d = json.loads(p.read_text(encoding="utf-8"))
d["per_cell_sd_median"] = sd_ratio
d["per_cell_sd_median_log"] = float(np.median(np.std(np.log(arr), axis=0, ddof=1)))
d["sd_correction"] = ("stored value was 0.0407, which matches neither the ratio SD "
                      f"({sd_ratio:.4f}) nor the log-ratio SD")
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print(f"seed_scatter: SD median {sd_ratio:.4f}")

# --- 3. samesign quotable ----------------------------------------------------
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_verdict.json"
d = json.loads(p.read_text(encoding="utf-8"))
flat = d["final_fit"]["flat_combinatorial"]
ss = d["final_fit"]["samesign_combinatorial"]
mid = 0.5 * (flat["signal_frac"] + ss["signal_frac"])
d["so_the_quotable_number"] = (
    f"signal fraction {mid*100:.1f} +/- "
    f"{0.5*abs(flat['signal_frac']-ss['signal_frac'])*100:.1f}% "
    f"(midpoint of the two background models, half their spread); "
    f"the models individually give {flat['signal_frac']*100:.1f}% and "
    f"{ss['signal_frac']*100:.1f}%")
d["quotable_correction"] = ("the earlier string said 75.2% / S/B 3.0, which came from "
                            "an earlier fit; the stored final_fit is 76.81/76.28")
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print(f"samesign: quotable now {mid*100:.1f}%")

# --- 4. budget evidence path -------------------------------------------------
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json"
d = json.loads(p.read_text(encoding="utf-8"))
fixed = 0
for r in d.get("rows", []):
    ev = str(r.get("evidence", ""))
    if ev == "results/ml/hist_validation.json":
        r["evidence"] = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"
        fixed += 1
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print(f"budget: {fixed} evidence path(s) repointed to v10")

# --- 5. paper ----------------------------------------------------------------
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
FIX = [
    (r"$\mathbf{18}$ of the 36 cells disagree on pass/fail",
     r"$\mathbf{16}$ of the 36 cells disagree on pass/fail"),
    (r"slices and a per-cell ratio scatter of $4.1\%$ in the median cell",
     r"slices and a per-cell ratio scatter of $3.0\%$ in the median cell"),
]
applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old[:60])
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"paper: {applied}/{len(FIX)} corrections")
