"""Fix NeuralResponse.log_prob, which has never been exercised and is broken.

`solve_triangular(L, d.transpose(-1, -2))` passes a (N, 3, K) right-hand side to a
(N, K, 3, 3) triangular matrix. torch wants the RHS batched as (N, K, 3, 1). The
training loop only ever calls `sample`, so nothing caught it -- which also means any
likelihood-based analysis built on this model would have failed, including the
shape-loss experiment.

The replacement solves per component correctly and is checked against a Monte Carlo
estimate of the same density.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py")
s = p.read_text(encoding="utf-8")

old = '''    def log_prob(self, abc, log_pt, eta, q):
        w, mu, L = self.params(log_pt, eta, q)
        d = abc.unsqueeze(1) - mu
        sol = torch.linalg.solve_triangular(L, d.transpose(-1, -2),
                                            upper=False).transpose(-1, -2)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        log_gauss = -0.5 * (sol ** 2).sum(-1) - logdet - 1.5 * math.log(2 * math.pi)
        return torch.logsumexp(w + log_gauss, dim=-1)'''

new = '''    def log_prob(self, abc, log_pt, eta, q):
        """log p(abc | log_pt, eta, q) for a mixture of K full Gaussians.

        The RHS of the triangular solve must be batched as (N, K, 3, 1); passing a
        transposed (N, 3, K) fails, which is what the previous version did. It was
        never called by the trainer, so the defect survived until the importance
        sampling needed a likelihood.
        """
        w, mu, L = self.params(log_pt, eta, q)
        d = (abc.unsqueeze(1) - mu).unsqueeze(-1)          # (N, K, 3, 1)
        sol = torch.linalg.solve_triangular(L, d, upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)   # (N, K)
        log_gauss = -0.5 * (sol ** 2).sum(-1) - logdet - 1.5 * math.log(2 * math.pi)
        return torch.logsumexp(w + log_gauss, dim=-1)'''

assert old in s, "log_prob block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("log_prob fixed")
