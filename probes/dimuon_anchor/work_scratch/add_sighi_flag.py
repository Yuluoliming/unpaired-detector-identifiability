"""The angular resolution cap is 3500x the physical value.

sig_hi is the per-dimension upper bound on the learned core scale:
    sig_hi = (0.06, 0.35, 0.35)
for (dpt/pt, deta, dphi). The measured angular resolution is ~1e-4 in both eta and phi,
so a cap of 0.35 lets a small subset of muons receive an angular smearing three orders of
magnitude beyond anything the detector does. Those events are invisible to a fitted width
-- they are too few -- but they broaden the mass distribution at the 20% level bin by bin,
which is the shape residual still visible in the corrected figure.

This exposes --sig-hi-bc so the cap can be tightened and the effect measured.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

s = s.replace('    ap.add_argument("--sig-hi-a", type=float, default=0.06)',
              '    ap.add_argument("--sig-hi-a", type=float, default=0.06,\n'
              '                    help="cap on sigma(dpt/pt)")\n'
              '    ap.add_argument("--sig-hi-bc", type=float, default=0.35,\n'
              '                    help="cap on sigma(deta) and sigma(dphi). The physical "\n'
              '                         "angular resolution is ~1e-4, so 0.35 leaves three "\n'
              '                         "orders of magnitude of unphysical headroom")', 1)

s = s.replace('    sig_hi = (args.sig_hi_a,) + (0.35,) * (n_comp - 1)',
              '    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("--sig-hi-bc added")
