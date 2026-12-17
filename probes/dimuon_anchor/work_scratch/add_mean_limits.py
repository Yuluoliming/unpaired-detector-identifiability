"""Borrow mean_residual_limits from the fork and make it a hinge, not a target.

OTUS's fork declares mean_residual_limits = [0.35, 0.3, 0.25] per dimension. Read as a
hard bound it says: the response may carry a systematic shift in any direction, but not
an unbounded one. That is exactly the constraint our fit lacks -- the peak-position term
is normalised by a 45 MeV width, so the model can put a 20 mrad shift in eta and 30 mrad
in phi, invisible to the mass.

This implements it as a hinge: nothing is paid while |mean residual| stays under the
limit, and the square of the excess is charged beyond it. A quadratic pull toward zero
would be wrong -- a pT scale of ~1% is physical and must not be suppressed.

The limits below are chosen per dimension from the physics:
    a (dpt/pt)  20e-3    a 2% momentum scale is plausible
    b (deta)     2e-3    the measured angular resolution is ~1e-4
    c (dphi)     2e-3    likewise
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

# the sampler must expose all three components per muon
s = s.replace(
    '''    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    return m, ie * N_PT + ip, (aa[0], aa[1])''',
    '''    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    return m, ie * N_PT + ip, ((aa[0], bb[0], cc[0]), (aa[1], bb[1], cc[1]))''', 1)

# the hinge, applied to both muons and all three components
s = s.replace(
    '''                if W_SKEW > 0:
                    for res in resid:
                        r = res[sel]
                        sd = r.std().clamp_min(1e-12)
                        sk = torch.mean(((r - r.mean()) / sd) ** 3)
                        total = total + W_SKEW * sk * sk
                used += 1''',
    '''                if W_SKEW > 0:
                    for comps in resid:
                        r = comps[0][sel]
                        sd = r.std().clamp_min(1e-12)
                        sk = torch.mean(((r - r.mean()) / sd) ** 3)
                        total = total + W_SKEW * sk * sk
                if W_MEAN > 0:
                    for comps in resid:
                        for comp, lim in zip(comps, MEAN_LIMITS):
                            excess = (comp[sel].mean().abs() - lim).clamp_min(0.0)
                            total = total + W_MEAN * excess * excess
                used += 1''', 1)

s = s.replace('W_SKEW = 0.0   # penalty on the squared skewness of the residual, per bin',
              'W_SKEW = 0.0   # penalty on the squared skewness of the residual, per bin\n'
              'W_MEAN = 0.0   # weight of the mean-residual hinge\n'
              'MEAN_LIMITS = (0.020, 0.002, 0.002)  # |mean residual| allowed, per dimension',
              1)

s = s.replace('    ap.add_argument("--w-skew", type=float, default=0.0,',
              '    ap.add_argument("--w-mean", type=float, default=0.0,\n'
              '                    help="weight of the hinge on |mean residual|; borrowed "\n'
              '                         "from the OTUS fork\'s mean_residual_limits")\n'
              '    ap.add_argument("--mean-limit-bc", type=float, default=2e-3,\n'
              '                    help="allowed |mean residual| in eta and phi")\n'
              '    ap.add_argument("--w-skew", type=float, default=0.0,', 1)

s = s.replace('    global MU_ERR, W_SKEW',
              '    global MU_ERR, W_SKEW, W_MEAN, MEAN_LIMITS', 1)
s = s.replace('    W_SKEW = float(args.w_skew)',
              '    W_SKEW = float(args.w_skew)\n'
              '    W_MEAN = float(args.w_mean)\n'
              '    MEAN_LIMITS = (0.020, float(args.mean_limit_bc), float(args.mean_limit_bc))',
              1)

p.write_text(s, encoding="utf-8", newline="\n")
print("mean-residual hinge added: --w-mean, --mean-limit-bc")
