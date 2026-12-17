import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")

# device support
s = s.replace(
'''    def __init__(self, ckpt: str, prior_pt: np.ndarray | None = None,
                 region: str = "jpsi", n_prior_bins: int = 120,
                 pt_range=(0.5, 60.0)):
        self.sim = FastSimulator(ckpt, device="cpu", seed=2024)
        self.sim.model.eval()''',
'''    def __init__(self, ckpt: str, prior_pt: np.ndarray | None = None,
                 region: str = "jpsi", n_prior_bins: int = 120,
                 pt_range=(0.5, 60.0), device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.sim = FastSimulator(ckpt, device=str(self.device), seed=2024)
        self.sim.model.eval()''')

s = s.replace(
'''        self.a_grid = np.linspace(A_LO, A_HI, A_N)
        self.n_prior = int(prior_pt.size)''',
'''        self.a_grid = np.linspace(A_LO, A_HI, A_N)
        self.n_prior = int(prior_pt.size)
        # keep the prior on the device so the whole posterior stays on the GPU
        self._lp = torch.as_tensor(np.log(np.asarray(self.prior_dens, np.float32)),
                                   device=self.device)
        self._pc = torch.as_tensor(np.asarray(self.prior_centers, np.float32),
                                   device=self.device)
        self._a = torch.as_tensor(self.a_grid, dtype=torch.float32,
                                  device=self.device)''')

# GPU prior interpolation
s = s.replace(
'''        pc = np.asarray(self.prior_centers, np.float32)
        # log prior density, interpolated in log pT_true
        lp = np.log(np.asarray(self.prior_dens, np.float32))
        idx = np.searchsorted(pc, pt_true.detach().numpy())
        idx = np.clip(idx, 1, pc.size - 1)
        lo = lp[idx - 1]
        hi = lp[idx]
        frac = (pt_true.detach().numpy() - pc[idx - 1]) / (pc[idx] - pc[idx - 1])
        lp_at = torch.as_tensor(lo + frac * (hi - lo), dtype=torch.float32)''',
'''        # log prior density interpolated in truth pT, entirely on the device:
        # torch.searchsorted avoids the CPU round-trip that made the CPU path slow
        idx = torch.searchsorted(self._pc, pt_true).clamp(1, self._pc.numel() - 1)
        x0 = self._pc[idx - 1]
        x1 = self._pc[idx]
        frac = (pt_true - x0) / (x1 - x0).clamp_min(1e-6)
        lp_at = self._lp[idx - 1] + frac * (self._lp[idx] - self._lp[idx - 1])''')

# move inputs to device
s = s.replace(
'''        pt_reco = torch.as_tensor(pt_reco, dtype=torch.float32)
        eta = torch.as_tensor(eta, dtype=torch.float32)
        q = torch.as_tensor(q, dtype=torch.float32)''',
'''        pt_reco = torch.as_tensor(pt_reco, dtype=torch.float32, device=self.device)
        eta = torch.as_tensor(eta, dtype=torch.float32, device=self.device)
        q = torch.as_tensor(q, dtype=torch.float32, device=self.device)''')
s = s.replace(
'''        a = torch.as_tensor(self.a_grid, dtype=torch.float32).unsqueeze(0).expand(n, -1)''',
'''        a = self._a.unsqueeze(0).expand(n, -1)''')

# bigger chunk now that it is on GPU
s = s.replace("    def encode(self, pt_reco, eta, q, chunk: int = 200_000):",
              "    def encode(self, pt_reco, eta, q, chunk: int = 500_000):")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched encoder for GPU:", "searchsorted" in s)
