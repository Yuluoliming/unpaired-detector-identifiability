"""The selftest fed the simulator observed kinematics instead of the rebuilt truth.

validate_hist (and therefore every gauge number) applies the response to the truth
rebuilt at the PDG mass: rebuild_at_mass_4vec rescales the pair so its invariant mass is
exactly M0, which shifts the individual momenta by a fraction of a per mille. The
selftest passed the raw observed pT/eta/phi, so it sampled a slightly different input
distribution and obtained 30.1 MeV against the closure's 27.6.

This is the seventh defect in the chain, and the reason it took seven is that each fix
was validated against a different reference rather than against one another.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py")
s = p.read_text(encoding="utf-8")

old = '''    rec = fs.pair(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA], d["q1"][iA],
                  d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], d["q2"][iA])
    sim = rec["m"]'''
new = '''    # the response is applied to the REBUILT truth, as the closure does -- not to the
    # observed kinematics, which differ by the mass constraint
    def kin_of(mu):
        px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
        pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
        return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)

    k1, k2 = kin_of(tA1), kin_of(tA2)
    rec = fs.pair(k1[0], k1[1], k1[2], d["q1"][iA],
                  k2[0], k2[1], k2[2], d["q2"][iA])
    sim = rec["m"]'''
assert old in s, "selftest pair call not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("selftest now feeds the rebuilt truth")
