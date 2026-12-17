import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/observable_gain.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
s = s.replace('''def observables(g, truth=None):''',
'''def pair_from_truth(truth):
    """The truth dict is (tpt,teta,tphi,upt,ueta,uphi); convert to two muon dicts."""
    return ({"pt": truth["tpt"], "eta": truth["teta"], "phi": truth["tphi"]},
            {"pt": truth["upt"], "eta": truth["ueta"], "phi": truth["uphi"]})


def observables(g, truth=None):''')
s = s.replace("        d = ang - opening_angle(truth)",
              "        d = ang - opening_angle(pair_from_truth(truth))")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("truth-to-pair conversion added")
