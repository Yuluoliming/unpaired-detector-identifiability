import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/extA_feasibility.py")
s = p.read_text(encoding="utf-8")
start = s.index("    out = {}\n    for tag, hist_fn in")
end = s.index('    out["prior_width_MeV"]')
new = '''    out = {}
    for tag, hist_fn in (("hard", lambda m: hard_hist(m, edges)),
                         ("soft", lambda m: soft_hist(m, edges, binw))):
        params_before = [p.detach().clone() for p in sim.model.parameters()]
        t0 = time.perf_counter()
        # DIFFERENTIABLE path: reco_from_truth is @torch.no_grad() and returns
        # numpy, so we call model.sample() directly. The reparameterisation
        # sel_mu + L*eps keeps the gradient for means and scales; the discrete
        # component choice carries none (standard mixture caveat).
        gen = torch.Generator().manual_seed(7)
        ab1, _ = sim.model.sample(torch.log(tp["pt1"]) / 5.0, tp["eta1"], tp["q1"], generator=gen)
        ab2, _ = sim.model.sample(torch.log(tp["pt2"]) / 5.0, tp["eta2"], tp["q2"], generator=gen)
        pt_r1 = tp["pt1"] * (1.0 + ab1[:, 0]); eta_r1 = tp["eta1"] + ab1[:, 1]; phi_r1 = tp["phi1"] + ab1[:, 2]
        pt_r2 = tp["pt2"] * (1.0 + ab2[:, 0]); eta_r2 = tp["eta2"] + ab2[:, 1]; phi_r2 = tp["phi2"] + ab2[:, 2]
        MU2 = 0.1056583755 ** 2
        px1 = pt_r1 * torch.cos(phi_r1); py1 = pt_r1 * torch.sin(phi_r1); pz1 = pt_r1 * torch.sinh(eta_r1)
        px2 = pt_r2 * torch.cos(phi_r2); py2 = pt_r2 * torch.sin(phi_r2); pz2 = pt_r2 * torch.sinh(eta_r2)
        e1 = torch.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU2)
        e2 = torch.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU2)
        m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
        mt = torch.sqrt(m2.clamp_min(1e-8))
        h_sim = hist_fn(mt)
        s0 = float(((data - bkg_t).sum() / h_sim.sum().clamp_min(1e-9)))
        pred = s0 * h_sim + bkg_t
        loss = poisson_nll(pred, data)
        loss.backward(retain_graph=True)
        grads = [p.grad for p in sim.model.parameters() if p.grad is not None]
        gnorm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
        dt = time.perf_counter() - t0
        with torch.no_grad():
            for p, b in zip(sim.model.parameters(), params_before):
                p.copy_(b)
        sim.model.zero_grad(set_to_none=True)
        out[tag] = {"grad_norm": gnorm, "loss": float(loss.detach()),
                    "pred_total": float(pred.sum()), "data_total": float(data.sum()),
                    "wall_ms": dt * 1000.0}
'''
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("rewritten to the differentiable path")
