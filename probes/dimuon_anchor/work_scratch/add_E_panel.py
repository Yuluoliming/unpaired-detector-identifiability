"""Add the x-space energy panel: E was the one observable with no data-vs-simulator plot.

pair_obs already computes E (the sum of the two muon energies), but the panel loop only
covered m, pt, px, py and pz. The pair energy runs from 11 to 261 GeV at the 0.2-99.8
percentile, with a 5.4 TeV maximum from the extreme forward pairs, so the panel is
clipped to 0-300 GeV like the others.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_spectra_panels.py")
s = p.read_text(encoding="utf-8")

old = '''        ("pz", "pair $p_z$ [GeV]", -120.0, 120.0),
    ]:'''
new = '''        ("pz", "pair $p_z$ [GeV]", -120.0, 120.0),
        # 0.2-99.8 percentile span is 11-261 GeV; the tail to 5.4 TeV is clipped
        ("E", "pair $E$ [GeV]", 0.0, 300.0),
    ]:'''
assert old in s, "panel list not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("E panel added")
