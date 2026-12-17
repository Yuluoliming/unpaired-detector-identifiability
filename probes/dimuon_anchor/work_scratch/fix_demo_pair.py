"""The demo's pair example used invented kinematics that give a 25 GeV mass.

A worked example has to be a real J/psi pair or it teaches the wrong thing: the response
is calibrated near the resonance and an arbitrary pair is outside the domain it was
validated on. This loads one pair from the open data, rebuilds its truth at the PDG mass
and runs it through the simulator.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_demo.py")
s = p.read_text(encoding="utf-8")

old = '''    args = (np.array([12.0]), np.array([0.8]), np.array([0.3]), np.array([1.0]),
            np.array([9.0]), np.array([-0.5]), np.array([-2.5]), np.array([-1.0]))
    out = fs.pair(*args)
    for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "m", "pt", "y"):
        print(f"  {k:6s} {np.atleast_1d(out[k])[0]:.4f}")'''

new = '''    # a real pair from the open data, with its truth rebuilt at the PDG mass -- the
    # same construction the calibration used
    from ml.spectra_closure import load_window  # noqa: E402
    from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

    M0 = RESONANCES["jpsi"].mass
    d = load_window(M0 - 0.02, M0 + 0.02, cap=200)
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][:1], d["eta1"][:1], d["phi1"][:1],
                                  d["pt2"][:1], d["eta2"][:1], d["phi2"][:1], M0)

    def kin_of(mu):
        px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
        pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
        return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)

    k1, k2 = kin_of(t1), kin_of(t2)
    print(f"  truth      pairs from the data window, mass forced to {M0:.4f} GeV")
    out = fs.pair(k1[0], k1[1], k1[2], d["q1"][:1],
                  k2[0], k2[1], k2[2], d["q2"][:1])
    print(f"  reco       m = {np.atleast_1d(out['m'])[0]:.4f} GeV  "
          f"(shift {(np.atleast_1d(out['m'])[0]-M0)*1000:+.1f} MeV)")
    for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "m", "pt", "y"):
        print(f"  {k:6s} {np.atleast_1d(out[k])[0]:.4f}")'''

assert old in s, "demo pair block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("demo pair example now uses a real J/psi pair")
