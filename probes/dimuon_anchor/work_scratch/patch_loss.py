"""Two loss fixes for the high-|eta| skew.

DIAGNOSIS
The peak-position term is normalised by sigma_meas:

    dm = (mu_sim - mu_meas) / sigma_meas        # sigma_meas ~ 45 MeV
    total += rr*rr + W_MU * dm*dm

so a 5 MeV position error contributes 0.012 against a width term of order one. The
position constraint is therefore ~45x weaker than intended, and at high |eta| -- where the
anchors are sparse -- the fit buys width with a one-sided tail instead of matching the
central value. That is the +0.85 skew and the +19% high-mass excess.

FIX 1  --mu-err: normalise the position term by the position's own precision instead of
       by the width. Default keeps the old behaviour so the change is an ablation.
FIX 2  --w-skew: penalise the square of the residual's skewness per bin. The skew is what
       produces the high-mass tail; the mean term alone cannot remove it.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

# --- 1. sample_bins_v2 returns the residuals too
s = s.replace(
    '''    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    return m, ie * N_PT + ip''',
    '''    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    return m, ie * N_PT + ip, (aa[0], aa[1])''', 1)

# --- 2. call sites
s = s.replace('            m, flat = sample_bins_v2(model, tm)      # sample once per region',
              '            m, flat, resid = sample_bins_v2(model, tm)   # sample once per region',
              1)

# --- 3. the loss itself
s = s.replace(
    '''                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                rr = torch.log(s_ / sm)
                dm = (mu - tgt["mu"]) / sm
                total = total + rr * rr + W_MU * dm * dm
                used += 1''',
    '''                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                rr = torch.log(s_ / sm)
                # normalise the position by its own precision, not by the width: with
                # sigma ~ 45 MeV and a position known to ~2 MeV the constraint was 20x
                # too weak, which is why the fit could buy width with a skewed tail
                dm = (mu - tgt["mu"]) / MU_ERR
                total = total + rr * rr + W_MU * dm * dm
                if W_SKEW > 0:
                    for res in resid:
                        r = res[sel]
                        sd = r.std().clamp_min(1e-12)
                        sk = torch.mean(((r - r.mean()) / sd) ** 3)
                        total = total + W_SKEW * sk * sk
                used += 1''', 1)

s = s.replace(
    '''                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                dm = (mu - tgt["mu"]) / sm
                total = total + W_MU * dm * dm
                used += 1''',
    '''                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                dm = (mu - tgt["mu"]) / MU_ERR
                total = total + W_MU * dm * dm
                used += 1''', 1)

# --- 4. CLI + the module-level constants they feed
s = s.replace('W_MU = 1.0     # weight of the peak-position term',
              'W_MU = 1.0     # weight of the peak-position term\n'
              'MU_ERR = 0.045  # scale the position term is normalised by, GeV.\n'
              '                # 0.045 reproduces the old (over-weak) behaviour;\n'
              '                # 0.002 is the anchor fit\'s actual position precision\n'
              'W_SKEW = 0.0   # penalty on the squared skewness of the residual, per bin',
              1)

s = s.replace('    ap.add_argument("--components", type=int, default=3,',
              '    ap.add_argument("--mu-err", type=float, default=0.045,\n'
              '                    help="GeV scale for the peak-position term; the anchor "\n'
              '                         "fit resolves the position to about 0.002 GeV, and "\n'
              '                         "0.045 (the old default) makes the term 20x weaker")\n'
              '    ap.add_argument("--w-skew", type=float, default=0.0,\n'
              '                    help="penalty weight on the squared residual skewness")\n'
              '    ap.add_argument("--components", type=int, default=3,', 1)

s = s.replace('    n_comp = int(args.components)',
              '    global MU_ERR, W_SKEW\n'
              '    MU_ERR = float(args.mu_err)\n'
              '    W_SKEW = float(args.w_skew)\n'
              '    n_comp = int(args.components)', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("loss patched: --mu-err and --w-skew")
