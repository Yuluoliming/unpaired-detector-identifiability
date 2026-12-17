"""Unify the benchmark's pass band with the band the paper declares.

`rochester_baseline.py` defines `TOL = log(1.10)` and compares `|log ratio| <= TOL`.
`baseline_benchmark.py` imports that constant, so the benchmark table (the 71% vs 45%
comparison) was counted with the LOG-symmetric band while the closure table uses
`|ratio - 1| <= 0.10`, which is what the paper states. Two conventions for two tables
in the same paper.

This makes the absolute band the single definition and keeps the log band only where a
logarithmic test is genuinely wanted.
"""
import pathlib

# --- 1. the baseline module: absolute band becomes authoritative
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline.py")
s = p.read_text(encoding="utf-8")
old = 'TOL = np.log(1.10)          # the 10% band used everywhere else'
new = ('# The paper declares |ratio - 1| <= BAND. A log-symmetric band is kept as a '
       'separate\n# constant because it is stricter below unity; it must not be used '
       'for a pass count.\nBAND = 0.10\nTOL = np.log(1.10)          '
       '# log-symmetric band, kept for the pairwise comparison only')
assert old in s, "TOL line not found in rochester_baseline.py"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("rochester_baseline: BAND=0.10 added, TOL kept separately")

# --- 2. the benchmark: count with the absolute band
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_benchmark.py")
t = q.read_text(encoding="utf-8")
t = t.replace("    TOL, anchor_bins, loss_of, losses, truth_binned,",
              "    BAND, TOL, anchor_bins, loss_of, losses, truth_binned,")
old_score = '''    oos = [x for reg in ("psi2s", "ups1s") for x in rows.get(reg, [])]
    lr = np.array([abs(np.log(ss / sm)) for _, ss, _, sm, _ in oos]) if oos else np.zeros(0)
    ins = rows.get("jpsi", [])
    lri = np.array([abs(np.log(ss / sm)) for _, ss, _, sm, _ in ins]) if ins else np.zeros(0)
    return {"n_params": 0, "oos_n": int(lr.size),
            "oos_pass": int(np.sum(lr <= TOL)) if lr.size else 0,
            "oos_pass_frac": float(np.mean(lr <= TOL)) if lr.size else 0.0,
            "median_abs_log": float(np.median(lr)) if lr.size else float("nan"),
            "mean_log_sq": float(np.mean(lr ** 2)) if lr.size else float("nan"),
            "in_sample_pass": int(np.sum(lri <= TOL)) if lri.size else 0,
            "in_sample_n": int(lri.size)}'''
new_score = '''    oos = [x for reg in ("psi2s", "ups1s") for x in rows.get(reg, [])]
    # the paper's band is |ratio - 1| <= BAND; the log band is reported alongside only
    # so that the two conventions can be compared, never as the headline count
    dev = np.array([abs(ss / sm - 1.0) for _, ss, _, sm, _ in oos]) if oos else np.zeros(0)
    lr = np.array([abs(np.log(ss / sm)) for _, ss, _, sm, _ in oos]) if oos else np.zeros(0)
    ins = rows.get("jpsi", [])
    devi = np.array([abs(ss / sm - 1.0) for _, ss, _, sm, _ in ins]) if ins else np.zeros(0)
    return {"n_params": 0, "oos_n": int(dev.size),
            "oos_pass": int(np.sum(dev <= BAND)) if dev.size else 0,
            "oos_pass_frac": float(np.mean(dev <= BAND)) if dev.size else 0.0,
            "oos_pass_log_band": int(np.sum(lr <= TOL)) if lr.size else 0,
            "median_abs_log": float(np.median(lr)) if lr.size else float("nan"),
            "mean_log_sq": float(np.mean(lr ** 2)) if lr.size else float("nan"),
            "in_sample_pass": int(np.sum(devi <= BAND)) if devi.size else 0,
            "in_sample_n": int(devi.size)}'''
assert old_score in t, "score() block not found in baseline_benchmark.py"
t = t.replace(old_score, new_score, 1)
t = t.replace('           "protocol": ("every analytic row is a point in the parameter space of "',
              '           "band": "|sigma_sim/sigma_data - 1| <= 0.10 (the paper\'s convention)",\n'
              '           "protocol": ("every analytic row is a point in the parameter space of "')
q.write_text(t, encoding="utf-8", newline="\n")
print("baseline_benchmark: pass count now uses |ratio-1| <= 0.10")
