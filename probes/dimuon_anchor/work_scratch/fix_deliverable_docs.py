"""Two fixes to the deliverable.

1. ACCURACY still carried the pre-fix gauges (0.079 / 0.107). The corrected values,
   after the charge and log/5 bugs, are 0.061 / 0.067 / 0.031.

2. The demo printed ONE draw of the residual, which came out at -2.5% in pT -- a tail
   draw from a mixture whose tail component reaches 35%. One number from a heavy-tailed
   model is misleading; the demo should show the distribution.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim.py")
s = p.read_text(encoding="utf-8")

old = '''    "core_width_gauge_pm_50MeV": {
        "value": 0.000, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge_pm_50MeV": {
        "value": 0.079, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "mass_w1_gauge_pm_50MeV": {
        "value": 0.107, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},'''
new = '''    "core_width_gauge_pm_50MeV": {
        "value": 0.031, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge_pm_50MeV": {
        "value": 0.061, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "mass_w1_gauge_pm_50MeV": {
        "value": 0.067, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "core_width_MeV": {
        "value": {"data": 26.7, "simulator": 27.6},
        "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "in a +-50 MeV window; the pair is at the noise floor"},'''
assert old in s, "ACCURACY block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("ACCURACY updated to the corrected gauges")

q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_demo.py")
t = q.read_text(encoding="utf-8")
old_demo = '''    pt, eta, phi, q = 12.0, 0.8, 0.3, 1.0
    print(f"  truth      pt={pt}  eta={eta}  phi={phi}  q={q}")
    r = fs.reco_from_truth(np.array([pt]), np.array([eta]),
                           np.array([phi]), np.array([q]))
    print(f"  reco       pt={r['pt'][0]:.4f}  eta={r['eta'][0]:.4f}  "
          f"phi={r['phi'][0]:.4f}")
    print(f"  residual   dpt/pt={(r['pt'][0]/pt-1)*100:+.3f}%  "
          f"deta={r['eta'][0]-eta:+.2e}  dphi={r['phi'][0]-phi:+.2e}")'''
new_demo = '''    # one draw from a heavy-tailed mixture is not informative; the same muon repeated
    # 20k times shows the response distribution, which is what you actually get
    pt, eta, phi, q = 12.0, 0.8, 0.3, 1.0
    n = 20_000
    print(f"  truth      pt={pt}  eta={eta}  phi={phi}  q={q}   ({n:,} draws)")
    r = fs.reco_from_truth(np.full(n, pt), np.full(n, eta),
                           np.full(n, phi), np.full(n, q))
    dpt = (r["pt"] / pt - 1) * 100
    deta = r["eta"] - eta
    dphi = r["phi"] - phi
    for name, d, unit, scale in (("dpt/pt", dpt, "%", 1.0),
                                 ("deta", deta, "rad", 1.0),
                                 ("dphi", dphi, "rad", 1.0)):
        lo, med, hi = np.percentile(d, [16, 50, 84])
        print(f"  {name:8s} median {med*scale:+.3e} {unit}   "
              f"68% [{lo*scale:+.3e}, {hi*scale:+.3e}] {unit}")'''
assert old_demo in t, "demo block not found"
t = t.replace(old_demo, new_demo, 1)
q.write_text(t, encoding="utf-8", newline="\n")
print("demo now shows the distribution, not one draw")
