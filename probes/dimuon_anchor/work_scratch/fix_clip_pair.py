"""Clip the PAIR, not each muon independently.

After clipping, the two muons had different surviving counts and could not be paired.
The clip has to be decided jointly: if either muon's draw is outside, drop both.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/clip_test.py")
s = p.read_text(encoding="utf-8")

old = '''        sims, n_clipped, n_total = [], 0, 0
        for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
            pt, eta, phi = kin(mu)
            lpt = torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32)
            et = torch.as_tensor(eta, dtype=torch.float32)
            qt = torch.as_tensor(q, dtype=torch.float32)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                sigma = net.core_sigma(lpt, et, qt).numpy()
                abc, _ = net.sample(lpt, et, qt, generator=g)
            a, b, cc = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            if nsigma is not None:
                ok = np.abs(a) < nsigma * sigma[:, 0]
                n_clipped += int((~ok).sum()); n_total += a.size
                a, b, cc = a[ok], b[ok], cc[ok]
                pt, eta, phi = pt[ok], eta[ok], phi[ok]
            sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + cc))
        f = fracs(mass(*sims))'''

new = '''        draws = []
        for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
            pt, eta, phi = kin(mu)
            lpt = torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32)
            et = torch.as_tensor(eta, dtype=torch.float32)
            qt = torch.as_tensor(q, dtype=torch.float32)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                sigma = net.core_sigma(lpt, et, qt).numpy()
                abc, _ = net.sample(lpt, et, qt, generator=g)
            draws.append({"pt": np.asarray(pt), "eta": eta, "phi": phi,
                          "a": abc[:, 0].numpy(), "b": abc[:, 1].numpy(),
                          "c": abc[:, 2].numpy(), "sigma": sigma[:, 0]})
        ok = np.ones(draws[0]["a"].size, bool)
        if nsigma is not None:
            for dd in draws:
                ok &= np.abs(dd["a"]) < nsigma * dd["sigma"]
        n_clipped += int((~ok).sum()); n_total += ok.size
        sims = [build(dd["pt"][ok] * (1 + dd["a"][ok]), dd["eta"][ok] + dd["b"][ok],
                      dd["phi"][ok] + dd["c"][ok]) for dd in draws]
        f = fracs(mass(*sims))'''

assert old in s, "clip block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("clip applied to the pair")
