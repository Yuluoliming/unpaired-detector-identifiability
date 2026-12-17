import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_scaling.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

s = s.replace('JAC = ROOT / "results" / "ml" / "fisher_jacobian.npz"',
              'JAC = ROOT / "results" / "ml" / "fisher_jacobian.npz"\n'
              'SUM = ROOT / "results" / "anchoring" / "summary.json"')
s = s.replace('''def main() -> int:
    d = np.load(JAC)
    J, w = d["J"], d["widths"]
    n = J.shape[0]
    C = np.diag((REL * w) ** 2)
    print(f"Jacobian {J.shape}, {n} cells, {J.shape[1]} parameters")''',
'''def measured_relative_errors():
    """Per-cell anchor relative error (sigma_err/sigma) keyed by (ieta, ipt)."""
    import json
    from measure_anchor import ETA_EDGES, PT_EDGES
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    out = {}
    for s_ in summ["regions"]["jpsi"]["slices"]:
        f = s_.get("fit")
        if not s_.get("usable") or not f or not f.get("sigma_err"):
            continue
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5*(s_["abseta"][0]+s_["abseta"][1]),
                                         side="right") - 1, 0, len(ETA_EDGES)-2))
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5*(s_["apt"][0]+s_["apt"][1]),
                                         side="right") - 1, 0, len(PT_EDGES)-2))
        out[(ie, ip)] = f["sigma_err"] / f["sigma"]
    return out


def main() -> int:
    d = np.load(JAC)
    J, w, cells = d["J"], d["widths"], d["cells"]
    n = J.shape[0]
    # USE THE MEASURED per-cell anchor errors, not a flat assumption
    meas = measured_relative_errors()
    rel = np.array([meas.get((int(c[0]), int(c[1])), REL) for c in cells])
    C = np.diag((rel * w) ** 2)
    print(f"Jacobian {J.shape}, {n} cells, {J.shape[1]} parameters")
    print(f"  per-cell anchor error: median {np.median(rel)*100:.2f}%  "
          f"range {rel.min()*100:.2f}-{rel.max()*100:.2f}%")''')
s = s.replace('           "assumed_relative_uncertainty": REL,',
              '           "per_cell_relative_error": {"source": "measured sigma_err/sigma",\n'
              '                                       "median": float(np.median(rel)),\n'
              '                                       "min": float(rel.min()),\n'
              '                                       "max": float(rel.max())},')
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
import ast; ast.parse(s)
print("scaling now uses measured per-cell errors")
