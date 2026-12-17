import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
"""            tmap.setdefault(region, {})[ie * N_PT + ip] = v["sigma"]""",
"""            tmap.setdefault(region, {})[ie * N_PT + ip] = {
                "sigma": v["sigma"], "mu": v["mu"]}""")

s = s.replace(
"""    def loss_fn():
        total = torch.zeros((), device=device); used = 0; det = {}
        for region, tm in truths.items():
            want = tmap.get(region)
            if not want:
                continue
            m, flat = sample_bins_v2(model, tm)
            for b, sm in want.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s, _ = soft_core_sigma(m[sel], tm.mass)
                rr = torch.log(s / sm)
                total = total + rr * rr
                used += 1
                det[region, b] = (float(s.detach()), sm, n)
        return total, used, det""",
"""    def loss_fn():
        total = torch.zeros((), device=device); used = 0; det = {}
        for region, tm in truths.items():
            want = tmap.get(region)
            if not want:
                continue
            m, flat = sample_bins_v2(model, tm)
            for b, tgt in want.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                # width term
                rr = torch.log(s / sm)
                # PEAK POSITION term (normalised by the measured width):
                # without it the objective leaves the mean completely free and
                # the simulator came out with a +0.76% J/psi mass bias.
                dm = (mu - tgt["mu"]) / sm
                total = total + rr * rr + W_MU * dm * dm
                used += 1
                det[region, b] = (float(s.detach()), sm, n, float(mu.detach()),
                                  tgt["mu"])
        return total, used, det""")

s = s.replace('N_PAIRS = 200_000', 'N_PAIRS = 200_000\nW_MU = 1.0     # weight of the peak-position term')

s = s.replace(
"""    for (region, b), (s, sm, n) in sorted(det.items()):
        ie, ip = b // N_PT, b % N_PT
        print(f"  {region:7s} |eta| {Eb[ie]:.1f}-{Eb[ie+1]:.1f} "
              f"pT {Pb[ip]:5.1f}-{Pb[ip+1]:6.1f} sim={s*1000:8.2f} "
              f"meas={sm*1000:8.2f} ratio={s/sm:6.3f}")""",
"""    for (region, b), (s, sm, n, mu_s, mu_m) in sorted(det.items()):
        ie, ip = b // N_PT, b % N_PT
        print(f"  {region:7s} |eta| {Eb[ie]:.1f}-{Eb[ie+1]:.1f} "
              f"pT {Pb[ip]:5.1f}-{Pb[ip+1]:6.1f} sim={s*1000:8.2f} "
              f"meas={sm*1000:8.2f} ratio={s/sm:6.3f} "
              f"mu_sim={mu_s:.5f} mu_meas={mu_m:.5f}")""")

s = s.replace(
"""           "per_bin": [{"region": k[0], "ieta": k[1] // N_PT, "ipt": k[1] % N_PT,
                        "sigma_sim": v[0], "sigma_meas": v[1], "n_sim": v[2]}
                       for k, v in sorted(det.items())],""",
"""           "w_mu": W_MU,
           "per_bin": [{"region": k[0], "ieta": k[1] // N_PT, "ipt": k[1] % N_PT,
                        "sigma_sim": v[0], "sigma_meas": v[1], "n_sim": v[2],
                        "mu_sim": v[3], "mu_meas": v[4]}
                       for k, v in sorted(det.items())],""")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched; W_MU present:", "W_MU = 1.0" in s)
