import io
p = r"probes/2026-11-29_bg_weight_loop/v5_with_layer_b.py"
s = io.open(p, encoding="utf-8").read()
old = 'rec = np.load(os.path.join(HERE, "jpsi_weight_recipe_v4.npz"))'
new = 'rec = np.load(os.path.join(os.path.dirname(HERE), "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v4.npz"))'
assert old in s
io.open(p, "w", encoding="utf-8", newline="\n").write(s.replace(old, new, 1))
print("patched")
