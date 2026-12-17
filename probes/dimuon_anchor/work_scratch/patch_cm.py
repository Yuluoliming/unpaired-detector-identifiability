import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/common_mode.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            # blend the pT residuals: a' = w*a + g*g_shared, expressed as pT
            p1 = r1["pt1"] * w + r3["pt1"] * g
            p2 = r1["pt2"] * w + r3["pt2"] * g
            # the a2/b2/c2 side of r2 is unused; keep the pair from r1 with a
            # shared component taken from r3 (third independent draw)
            p1 = r1["pt1"] * w + g * (r3["pt1"] * 0.5 + r3["pt2"] * 0.5)
            p2 = r1["pt2"] * w + g * (r3["pt1"] * 0.5 + r3["pt2"] * 0.5)''',
'''            # blend in a SHARED component: both muons receive the same shift,
            # taken from a third independent draw of the same conditional
            # distribution, so the marginal width per muon is preserved and only
            # the inter-muon correlation changes.
            shared = 0.5 * (r3["pt1"] + r3["pt2"])
            p1 = w * r1["pt1"] + g * shared
            p2 = w * r1["pt2"] + g * shared''')
s = s.replace('        r2 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],\n                        k2["pt"], k2["eta"], k2["phi"], sel["q2"])\n', '')
p.write_text(s, encoding="utf-8", newline="\n")
print("cleaned dead code")
