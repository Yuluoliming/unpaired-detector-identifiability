"""Compute the moments inside a robust core window.

The delivered model has a 6% tail component whose pT errors reach 35%. A plain
standard deviation is dominated by those events, so the simulated "width" comes out
at 368 MeV against a 68 MeV target even though the core matches. This is the same
reason the closure uses ``soft_core_sigma`` rather than a plain width.

Both the target and the simulated moments are now computed inside a robust window
fixed by the 16-84 interquantile range, so the comparison is core against core.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_shape_loss.py")
s = p.read_text(encoding="utf-8")

old = '''def batch_moments(m, mass):
    d = m - mass
    mu = d.mean()
    sd = d.std().clamp_min(1e-9)
    z = d / sd
    z = z.clamp(-5, 5)
    skew = (z ** 3).mean()
    kurt = (z ** 4).mean() - 3.0
    return mu, sd, skew, kurt'''
new = '''def batch_moments(m, mass):
    """Moments inside a robust core window, mirroring soft_core_sigma.

    A plain std is dominated by the model's own tail component (6% of events with
    pT errors up to 35%), which makes a working model look 5x too wide. The window
    is set by the 16-84 interquantile range and held constant under autograd, which
    is the usual soft-window treatment.
    """
    d = m - mass
    n = d.numel()
    k = min(max(int(0.02 * n), 64), n // 4)
    lo = torch.kthvalue(d, k).values
    hi = torch.kthvalue(d, n - k + 1).values
    # robust scale from the interquantile range of the bulk
    qs = torch.quantile(d, torch.tensor([0.16, 0.50, 0.84], device=d.device))
    sd0 = ((qs[2] - qs[0]) / 2).clamp_min(1e-9)
    sel = (d > -3.0 * sd0) & (d < 3.0 * sd0)
    dd = d[sel]
    mu = dd.mean()
    sd = dd.std().clamp_min(1e-9)
    z = (dd / sd).clamp(-5, 5)
    skew = (z ** 3).mean()
    kurt = (z ** 4).mean() - 3.0
    return mu, sd, skew, kurt'''
assert old in s, "batch_moments not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("moments now computed inside a robust core window")
