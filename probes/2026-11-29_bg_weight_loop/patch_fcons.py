import io
p = r"probes/2026-11-29_bg_weight_loop/fcons.py"
s = io.open(p, encoding="utf-8").read()
old = '''    f = {}
    for name, wv in variants.items():
        f[name] = B.model_share("J", None, pool, wv)
        print("%-36s f_J window share %s" % (name, np.round(f[name][:, 15:35].sum(1), 5).tolist()), flush=True)'''
new = '''    c, win, lo, hi = B.masks("J")
    f = {}
    for name, wv in variants.items():
        f[name] = B.model_share("J", None, pool, wv)
        print("%-36s window %s ; control %s" % (name,
              np.round(f[name][:, win].sum(1), 6).tolist(), np.round(f[name][:, lo | hi].sum(1), 6).tolist()), flush=True)'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''    base = f["baseline (the old recipe)"]
    for name in variants:
        if name.startswith("baseline"):
            continue
        d = np.abs(f[name] - base)
        out[name] = {"max_abs_change_of_f": float(d.max()),
                     "rel_change_at_the_worst_bin": float((d / np.maximum(np.abs(base), 1e-12)).max())}
        print("%-36s max |df| %.3e  (relative %.3e)" % (name, d.max(), (d / np.maximum(np.abs(base), 1e-12)).max()), flush=True)'''
new2 = '''    base = f["baseline (the old recipe)"]
    out["window_control_baseline"] = {"window": base[:, win].sum(1).tolist(), "control": base[:, lo | hi].sum(1).tolist()}
    for name in variants:
        if name.startswith("baseline"):
            continue
        d = np.abs(f[name] - base)
        dw = np.abs(f[name][:, win].sum(1) - base[:, win].sum(1))
        dc = np.abs(f[name][:, lo | hi].sum(1) - base[:, lo | hi].sum(1))
        out[name] = {"max_abs_change_of_f_bin": float(d.max()),
                     "max_abs_change_window_sum": float(dw.max()),
                     "max_abs_change_control_sum": float(dc.max()),
                     "rel_change_window": float((dw / base[:, win].sum(1)).max()),
                     "rel_change_control": float((dc / base[:, lo | hi].sum(1)).max())}
        print("%-36s window sum |df| %.3e (rel %.3e) ; control sum |df| %.3e (rel %.3e)"
              % (name, dw.max(), (dw / base[:, win].sum(1)).max(),
                 dc.max(), (dc / base[:, lo | hi].sum(1)).max()), flush=True)'''
assert old2 in s
s = s.replace(old2, new2, 1)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
