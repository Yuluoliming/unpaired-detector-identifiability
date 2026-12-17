from pathlib import Path
p = Path("scripts_joint/structured_shape_feasibility.py")
t = p.read_text(encoding="utf-8")

# add z-source arg
old = """    parser.add_argument("--device", default="cpu")"""
new = """    parser.add_argument("--device", default="cpu")
    parser.add_argument("--z-source", choices=("filtered", "prior"), default="filtered")
    parser.add_argument("--upsilon-prior", type=Path, default=ladder.UPSILON_PRIOR_DEFAULT)"""
assert old in t
t = t.replace(old, new, 1)

# remove dead reducer code
old = """        if n_params == n_eta:
            reducer = np.zeros((n_eta, 2))
            reducer[:, 0] = 1.0
            reducer[:, 1] = 1.0
        else:
            reducer = None
        def expand(x: np.ndarray) -> np.ndarray:
            if reducer is None:
                return x.reshape(n_eta, 2)
            return np.repeat((x @ reducer.T)[..., None], 2, axis=2)[..., 0] * reducer
        # simpler: parameterise the family directly below
        def expand_simple(x: np.ndarray) -> np.ndarray:"""
new = """        def expand_simple(x: np.ndarray) -> np.ndarray:"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("patched")
