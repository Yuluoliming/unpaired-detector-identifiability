from pathlib import Path
p = Path("scripts_joint/structured_shape_feasibility.py")
t = p.read_text(encoding="utf-8")
old = """        def objective(factors: np.ndarray) -> float:
            predicted = np.sqrt(np.maximum(A @ (factors**2), 1e-30))"""
new = """        def objective(raw: np.ndarray) -> float:
            factors = np.repeat(raw, 2) if raw.size == n_eta else raw
            predicted = np.sqrt(np.maximum(A @ (factors**2), 1e-30))"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("fixed objective")
