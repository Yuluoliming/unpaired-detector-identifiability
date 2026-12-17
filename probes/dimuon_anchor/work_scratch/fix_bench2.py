import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_benchmark.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''def sample_sigma(fn, truth, seed):
    """Draw the response on a cell's truth and return the core mass width."""
    rng = np.random.default_rng(seed)
    out = []
    for tag in ("t", "u"):
        pt, eta, phi = truth[f"{tag}pt"], truth[f"{tag}eta"], truth[f"{tag}phi"]'''
new = '''def sample_sigma(fn, truth, seed):
    """Draw the response on a cell's truth and return the core mass width.

    `truth` is the tuple form produced by rochester_baseline.truth_binned:
    (pt1, eta1, phi1, pt2, eta2, phi2).
    """
    rng = np.random.default_rng(seed)
    pt1, eta1, phi1, pt2, eta2, phi2 = truth
    out = []
    for pt, eta, phi in ((pt1, eta1, phi1), (pt2, eta2, phi2)):'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("sample_sigma now matches the tuple form")
