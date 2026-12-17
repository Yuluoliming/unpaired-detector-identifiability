import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace("    def log_posterior(self, pt_reco, eta, q):",
              "    @torch.no_grad()\n    def log_posterior(self, pt_reco, eta, q):")
s = s.replace("        self.sim = FastSimulator(ckpt, device=\"cpu\", seed=2024)",
              "        self.sim = FastSimulator(ckpt, device=\"cpu\", seed=2024)\n"
              "        self.sim.model.eval()")
s = s.replace("            lp = self.log_posterior(pt_reco[s:e], eta[s:e], q[s:e]).numpy()",
              "            lp = self.log_posterior(pt_reco[s:e], eta[s:e], q[s:e]).cpu().numpy()")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: no_grad + eval + cpu().numpy()")
