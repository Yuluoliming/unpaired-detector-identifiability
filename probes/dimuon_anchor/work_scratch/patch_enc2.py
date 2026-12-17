import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
a = s.index("    def _log_residual_marginal(")
b = s.index("    def log_posterior(")
new = '''    def _log_residual_marginal(self, a, log_pt_true, eta, q):
        """log p(a | truth) for a batch, with `a`, `log_pt_true`, `eta`, `q` all
        shaped (N, G). The model expects 1-D conditioning, so everything is
        flattened, evaluated, then reshaped back to (N, G, K)."""
        n, g = log_pt_true.shape
        k = self.sim.model.k
        w, mu, L = self.sim.model.params(
            log_pt_true.reshape(-1), eta.reshape(-1), q.reshape(-1))
        log_w = w.view(n, g, k)                     # (N,G,K) log weights
        mu_a = mu.view(n, g, k, self.sim.model.d)[..., 0]   # (N,G,K)
        # marginal sd over the first residual coordinate: L = D C with C unit
        # diagonal lower triangular, so entry [0,0] of L is exactly D_0
        sd_a = L.view(n, g, k, self.sim.model.d, self.sim.model.d)[..., 0, 0]
        z = (a.unsqueeze(-1) - mu_a) / sd_a         # (N,G,K)
        log_g = -0.5 * z * z - torch.log(sd_a) - 0.5 * np.log(2 * np.pi)
        return torch.logsumexp(log_g + log_w, dim=-1)   # (N,G)

'''
s = s[:a] + new + s[b:]
s = s.replace('''        log_pt_true = torch.log(pt_true.clamp_min(1e-3)) - np.log(5.0) * 0.0
        # the decoder was conditioned on raw log pT (see FastSimulator.dimuon)
        log_pt_true = torch.log(pt_true.clamp_min(1e-3))''',
'''        log_pt_true = torch.log(pt_true.clamp_min(1e-3))   # (N,G)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: flatten -> params -> reshape (N,G,K)")
