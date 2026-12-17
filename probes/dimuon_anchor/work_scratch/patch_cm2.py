import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/common_mode.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            # blend in a SHARED component: both muons receive the same shift,
            # taken from a third independent draw of the same conditional
            # distribution, so the marginal width per muon is preserved and only
            # the inter-muon correlation changes.
            shared = 0.5 * (r3["pt1"] + r3["pt2"])
            p1 = w * r1["pt1"] + g * shared
            p2 = w * r1["pt2"] + g * shared''',
'''            # Blend the RESIDUALS, not the absolute pT. Mixing pT directly (the
            # first version) added g*(pT) ~ hundreds of MeV to the momentum and
            # blew the peak up to 288 MeV at rho = 0.02, which is what flagged the
            # bug. Residuals are dimensionless and the marginal distribution per
            # muon is preserved.
            a1 = r1["pt1"] / k1["pt"] - 1.0
            a2 = r1["pt2"] / k2["pt"] - 1.0
            a_sh = 0.5 * ((r3["pt1"] / k1["pt"] - 1.0) + (r3["pt2"] / k2["pt"] - 1.0))
            p1 = k1["pt"] * (1.0 + w * a1 + g * a_sh)
            p2 = k2["pt"] * (1.0 + w * a2 + g * a_sh)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: blend residuals")
