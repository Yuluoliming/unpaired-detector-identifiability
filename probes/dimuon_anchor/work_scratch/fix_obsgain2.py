import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/observable_gain.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''            k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
            f = lambda a: np.asarray(a, dtype=float).reshape(-1)
            entry = {}
            for tag, kk in (("t", k1), ("u", k2)):
                entry[f"{tag}pt"] = f(kk)["pt"]
                entry[f"{tag}eta"] = f(kk)["eta"]
                entry[f"{tag}phi"] = f(kk)["phi"]
            out[(ie, ip)] = entry'''
new = '''            # compute (pt, eta, phi) straight from the four-vectors: no
            # dict-of-arrays helper in the path, which is where the earlier
            # attempts kept going wrong
            entry = {}
            for tag, mu in (("t", mu1), ("u", mu2)):
                px = np.asarray(mu["px"]).reshape(-1)
                py = np.asarray(mu["py"]).reshape(-1)
                pz = np.asarray(mu["pz"]).reshape(-1)
                pt = np.hypot(px, py)
                entry[f"{tag}pt"] = pt
                entry[f"{tag}eta"] = np.arcsinh(pz / np.maximum(pt, 1e-12))
                entry[f"{tag}phi"] = np.arctan2(py, px)
            out[(ie, ip)] = entry'''
assert old in s
s = s.replace(old, new, 1)
# the helper is no longer needed
s = s.replace("from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec",
              "from otus_core import RESONANCES, rebuild_at_mass_4vec")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("four-vector extraction inlined; kin_from_muons removed from the path")
