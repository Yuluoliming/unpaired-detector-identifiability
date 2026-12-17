import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''        a = torch.as_tensor(self.a_grid, dtype=torch.float32).unsqueeze(0)
        pt_true = pt_reco.unsqueeze(1) / (1.0 + a)                   # (N,G)''',
'''        n = pt_reco.shape[0]
        # a must be (N, G): expanding a (1, G) grid against an (N, 1) conditioning
        # vector is what raised "expanded size (1) must match (N)".
        a = torch.as_tensor(self.a_grid, dtype=torch.float32).unsqueeze(0).expand(n, -1)
        pt_true = pt_reco.unsqueeze(1) / (1.0 + a)                   # (N,G)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: a is (N,G)")
