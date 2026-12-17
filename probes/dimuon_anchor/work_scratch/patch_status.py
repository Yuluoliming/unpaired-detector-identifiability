import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/simulate.py")
s = p.read_text(encoding="utf-8")
old = '''        "pass_rate": "22/36 slices within 10% (median ratio 0.94-0.97)",'''
new = '''        "pass_rate": _pass_rate_text(),'''
assert old in s
s = s.replace(old, new)

helper = '''

def _pass_rate_text() -> str:
    """Read the pass rate from the stored validation instead of hardcoding it.

    This declaration used to say "22/36, median 0.94-0.97" long after the model
    had moved to 29/36, medians 0.987-1.023. A scope statement that lags the
    artefact is worse than no statement, so it is derived from the JSON.
    """
    p = ROOT / "results" / "ml" / "hist_validation.json"
    if not p.exists():
        return "unknown (results/ml/hist_validation.json missing)"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return "unknown (hist_validation.json unreadable)"
    o = d["overall_primary"]
    meds = []
    for r in ("jpsi", "psi2s", "ups1s"):
        v = d["regions"].get(r) or {}
        rows = v.get("rows") or []
        if rows:
            meds.append(float(np.median([x["ratio"] for x in rows])))
    med_txt = (f"median ratio {min(meds):.3f}-{max(meds):.3f}"
               if meds else "median ratio n/a")
    return (f"{o['n_pass']}/{o['n_bins']} slices within "
            f"{int(d['tolerance']*100)}% ({med_txt})")

'''
s = s.replace("\n\ndef main(", helper + "\ndef main(")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched status to read the JSON")
