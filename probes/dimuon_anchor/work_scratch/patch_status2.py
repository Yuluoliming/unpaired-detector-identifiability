import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/simulate.py")
s = p.read_text(encoding="utf-8")

helper = '''

def _pass_rate_text() -> str:
    """Derive the scope statement from the stored validation.

    This used to be the literal string "22/36 ... (median ratio 0.94-0.97)" and
    stayed there while the model moved to 29/36 with medians 0.987-1.023. A
    declaration that lags its artefact is worse than no declaration.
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
        rows = (d["regions"].get(r) or {}).get("rows") or []
        if rows:
            meds.append(float(np.median([x["ratio"] for x in rows])))
    med_txt = (f"median ratio {min(meds):.3f}-{max(meds):.3f}"
               if meds else "median ratio n/a")
    return (f"{o['n_pass']}/{o['n_bins']} slices within "
            f"{int(d['tolerance'] * 100)}% ({med_txt})")

'''
s = s.replace("\n\ndef main(", helper + "\ndef main(", 1)

s = s.replace('    "pass_rate": "22/36 slices within 10% (median ratio 0.94-0.97)",',
              '    "pass_rate": _pass_rate_text(),')
s = s.replace('        "absolute pT / |eta| spectra (no efficiency or acceptance model)",',
              '        "absolute pT / |eta| spectra: the trigger efficiency IS measured "\n'
              '        "(results/ml/efficiency.json, KS on y 0.13-0.34) but is NOT applied "\n'
              '        "by this class",')
s = s.replace('    ap.add_argument("--ckpt", default=str(ROOT / "results" / "ml" / "neural_response_v3.pt"))',
              '    ap.add_argument("--ckpt", default=str(ROOT / "results" / "ml" / "neural_response_v7.pt"))')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched; has helper:", "_pass_rate_text" in s)
