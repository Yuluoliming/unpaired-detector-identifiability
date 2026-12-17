import torch
from otus_fastsim.models import B0Gauss
from otus_fastsim.models.b0_gauss import from_params_json, default_params_path, load_params

p = load_params()
m = from_params_json()
m.eval()
print("params path:", default_params_path())
print("cells:", m.n_cells, "eta bins:", m.n_eta_bins, "pt bins:", m.n_pt_bins)
n = 6
q = torch.tensor([1, -1, 1, -1, 1, -1], dtype=torch.int8)
pt = torch.tensor([5.0, 10.0, 50.0, 199.0, 300.0, 2.0], dtype=torch.float32)
eta = torch.tensor([0.1, -0.5, 1.3, -2.39, 2.5, 0.0], dtype=torch.float32)
phi = torch.tensor([0.0, 3.1, -3.1, 6.2, -6.2, 0.5], dtype=torch.float32)
z = torch.zeros(n, 3, dtype=torch.float32)
with torch.no_grad():
    out = m(q, pt, eta, phi, z)
for k, v in out.items():
    print(k, v.dtype, v.numpy())
print("cell idx:", m.cell_index(pt, eta, q).tolist())
print("meta n_cells:", m.metadata()["n_cells"], "r_k_variant:", m.metadata()["r_k_variant"])
