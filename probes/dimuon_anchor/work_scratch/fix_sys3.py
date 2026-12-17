import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")

# helper: derive the summary strings instead of hardcoding them
helper = '''

def _closure_text(hv):
    """Median ratios of the per-slice closure, read from the artifact."""
    if not hv:
        return "closure validation missing"
    meds = []
    for r in ("jpsi", "psi2s", "ups1s"):
        v = (hv.get("regions") or {}).get(r) or {}
        if v.get("median_ratio") is not None:
            meds.append(float(v["median_ratio"]))
    if not meds:
        return "closure ratios unavailable"
    return (f"10% (tolerance), median ratios {min(meds):.3f}-{max(meds):.3f}")


def _eff_text(eff):
    """KS range of the efficiency model over the regions it was tested on."""
    if not eff:
        return "not measured"
    ys = [v["ks_y_test"] for v in eff.values() if v.get("ks_y_test") is not None]
    et = [v["ks_abseta_test"] for v in eff.values()
          if v.get("ks_abseta_test") is not None]
    if not ys and not et:
        return "not measured"
    lo = min(ys + et); hi = max(ys + et)
    return f"KS {lo:.2f}-{hi:.2f} on the independent observables"

'''
s = s.replace("\n\ndef main(", helper + "\ndef main(", 1)

# 1) closure row
s = s.replace('"size": "10% (tolerance), median ratios 0.964-0.984",',
              '"size": _closure_text(hv),')
# 2) encoder row
s = s.replace('"size": "held-out Upsilon best (0.72)",',
              '''"size": ("best residual reduction: "
                     + min((f"{v['region']} {v['ratio']:.2f}" for v in kf.values()),
                           default="n/a")),''')
# 3) Z spectral closure size
s = s.replace('            "value": f"KS(pair pT) = {sc[\'z\'][\'pt_pair\'][\'ks\']:.3f}",\n            "size": "~4-5%",',
              '''            "value": f"KS(pair pT) = {sc['z']['pt_pair']['ks']:.3f}",
            "size": "weak evidence: the shape is the prior line shape, not the "
                    "response (background absorbs 88% of the window)",''')
# 4) quarkonia row size
s = s.replace('''            "size": "KS 0.85-0.99 on pT: the acceptance drives it, and the "
                    "efficiency is measured to KS 0.17-0.36 on y and |eta|",''',
              '''            "size": (f"KS(pair pT) = {sc['jpsi']['pt_pair']['ks']:.2f}: the acceptance "
                     f"drives it; efficiency " + _eff_text(eff)),''')
# 5) efficiency row size
s = s.replace('''            "size": "KS 0.13-0.34 on the independent observables",''',
              '''            "size": _eff_text(eff),''')
p.write_text(s, encoding="utf-8", newline="\n")
print("derived strings wired")
