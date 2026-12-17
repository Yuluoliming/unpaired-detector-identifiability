# -*- coding: utf-8 -*-
"""Build idn_train_v13.py from idn_train.py v1.2 by exact, unique replacements (designer-side tool).

Reads  task_book\\idn\\idn_train.py of the base checkout (normalised sha256 checked).
Writes the path given as argv[1], with LF line ends.
"""
import hashlib
import sys

SRC = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\idn\idn_train.py"
SRC_SHA = "b20d143275eba7b205ee52652133349557cf6ff8412d63b592d8505263269231"

ANCHOR_FUNCS = '''def _sig(x, lib):
    return 0.5 * (1.0 + lib.tanh(0.5 * x))


def anchor_feats(m, eta, phi):
    """Numpy version of t_anchor_feats: (N, 60) from the pair mass (N,) and eta, phi (N, 2)."""
    w = _sig((m - ANC_LO) / ANC_TAU, np) * _sig((ANC_HI - m) / ANC_TAU, np)
    u = (m - ANC_M0) / ANC_S0
    mom = np.stack([w, w * u, w * u * u], axis=1)
    cols = []
    for q in (0, 1):
        ae = np.abs(eta[:, q])
        har = np.stack([np.ones_like(m), np.cos(phi[:, q]), np.sin(phi[:, q]),
                        np.cos(2.0 * phi[:, q]), np.sin(2.0 * phi[:, q])], axis=1)
        for grp in (ae < L.ETA_SPLIT, (ae >= L.ETA_SPLIT) & (ae < L.ETA_MAX)):
            cols.append((grp[:, None, None] * har[:, :, None] * mom[:, None, :]).reshape(m.shape[0], 15))
    return np.concatenate(cols, axis=1)


def t_anchor_feats(m, eta, phi):
    """The anchor statistics, one row per event (B, 60).  For each charge and each |eta| group of that muon:
    the harmonics 1, cos, sin, cos 2, sin 2 of that muon's phi times the moments 0, 1, 2 of the pair mass
    inside a soft window.  Their means are the quantities a fit of the mass anchors uses: how many pairs are
    in the peak, where the peak is and how wide it is, as functions of the muon's direction."""
    w = _sig((m - ANC_LO) / ANC_TAU, torch) * _sig((ANC_HI - m) / ANC_TAU, torch)
    u = (m - ANC_M0) / ANC_S0
    mom = torch.stack([w, w * u, w * u * u], dim=1)
    cols = []
    for q in (0, 1):
        ae = eta[:, q].abs()
        har = torch.stack([torch.ones_like(m), torch.cos(phi[:, q]), torch.sin(phi[:, q]),
                           torch.cos(2.0 * phi[:, q]), torch.sin(2.0 * phi[:, q])], dim=1)
        for grp in (ae < L.ETA_SPLIT, (ae >= L.ETA_SPLIT) & (ae < L.ETA_MAX)):
            cols.append((grp.to(m.dtype)[:, None, None] * har[:, :, None] * mom[:, None, :]).reshape(m.shape[0], 15))
    return torch.cat(cols, dim=1)


def t_anchor(F, target, var):
    """Mean over the statistics of (g1 - t)(g2 - t) h / var.  g1 and g2 are the means of the two halves of
    the batch (h rows each); t and var are the mean and the variance of the statistic over the data rows.
    The halves are independent, so the expectation is (E g - t)^2 h / var.  The square of one batch mean
    would add var(g) / var, a term that is smaller for a narrower generated distribution."""
    h = F.shape[0] // 2
    return ((F[:h].mean(dim=0) - target) * (F[h:2 * h].mean(dim=0) - target) * h / var.clamp_min(1e-30)).mean()


def loss_terms('''

ANCHOR_TEST = '''    # the anchor statistics.  (a) torch against numpy.  (b) batches drawn from a pool, target = the mean of
    # that pool: the two-half product has expectation 0, the square of one batch mean has expectation 1.
    xm = L.feat_hl(E["xpt"][ip], E["xeta"][ip], E["xphi"][ip])[:, 0]
    af = anchor_feats(xm, E["xeta"][ip], E["xphi"][ip])
    tm = gh[:, 0] * data["sc"]["hl_std"][0] + data["sc"]["hl_mean"][0]
    put("anc_feats", np.abs(t_anchor_feats(tm, eta, phi).cpu().numpy() - af).max(), 0.0, 1e-6)
    pool = torch.as_tensor(af, device=device)
    tp, vp = pool.mean(dim=0), pool.var(dim=0, unbiased=False)
    live = vp > 0.0
    rga = torch.Generator().manual_seed(23)
    two, one = [], []
    for _ in range(400):
        rows = pool[torch.randint(0, pool.shape[0], (512,), generator=rga).to(device)]
        two.append(float(t_anchor(rows, tp, vp)))
        one.append(float((((rows.mean(dim=0) - tp) ** 2)[live] * 512 / vp[live]).mean()))
    put("anc_unbiased", np.mean(two) / (np.std(two) / 20.0), 0.0, 4.0)
    put("anc_naive", np.mean(one), 1.0, 0.1)
    # the five-parameter family
'''

REPL = [
    ('TRAIN_VERSION = "idn_train v1.2 (2026-11-19)"', 'TRAIN_VERSION = "idn_train v1.3 (2026-11-19)"'),
    ('TERMS = ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_dir", "cost_lnpt", "cost_p4")\n',
     'TERMS = ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_dir", "cost_lnpt", "cost_p4", "anc")\n'
     '# anchor statistics: soft mass window (GeV), its edge width, and the centre and scale of the moments\n'
     'ANC_LO, ANC_HI, ANC_TAU, ANC_M0, ANC_S0 = 86.0, 96.0, 0.5, 91.0, 2.0\n'),
    ('            "sc": {k: f64(v) for k, v in sc.items()}}\n    if aux is not None:\n',
     '            "sc": {k: f64(v) for k, v in sc.items()}}\n'
     '    af = anchor_feats(L.feat_hl(E["xpt"][d], E["xeta"][d], E["xphi"][d])[:, 0], E["xeta"][d], E["xphi"][d])\n'
     '    data["anc_t"], data["anc_v"] = f64(af.mean(axis=0)), f64(af.var(axis=0))\n'
     '    if aux is not None:\n'),
    ('def loss_terms(', ANCHOR_FUNCS),
    ('        out["w1_hl"], out["w1_m"] = w.sum(), w[0]\n',
     '        out["w1_hl"], out["w1_m"] = w.sum(), w[0]\n'
     '    if "anc" in names:\n'
     '        m = gh[:, 0] * data["sc"]["hl_std"][0] + data["sc"]["hl_mean"][0]\n'
     '        out["anc"] = t_anchor(t_anchor_feats(m, eta, phi), data["anc_t"], data["anc_v"])\n'),
    ('    # the five-parameter family\n', ANCHOR_TEST),
    ('    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4"):\n',
     '    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4", "anc"):\n'),
    ('    put("grad_fd", worst, 0.0, 1e-4)\n',
     '    put("grad_fd", worst, 0.0, 1e-4)\n'
     '    # a change of scale of two per cent is seen by the anchor term\n'
     '    seen = (f(torch.full((1,), 2.0e-2, device=device, dtype=DT), "anc").item()\n'
     '            - f(torch.zeros(1, device=device, dtype=DT), "anc").item())\n'
     '    out["anc_sees_scale"] = [float(seen), 3.0, 0.0, bool(seen > 3.0)]\n'),
    ('    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4", "paired"):\n',
     '    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4", "anc", "paired"):\n'),
]

raw_bytes = open(SRC, "rb").read().replace(b"\r\n", b"\n")
if hashlib.sha256(raw_bytes).hexdigest() != SRC_SHA:
    sys.exit("idn_train.py is not v1.2")
s = raw_bytes.decode("utf-8")
for old, new in REPL:
    n = s.count(old)
    if n != 1:
        sys.exit("replacement not unique ({}): {!r}".format(n, old[:70]))
    s = s.replace(old, new)
out = s.encode("utf-8")
with open(sys.argv[1], "wb") as f:
    f.write(out)
print("written", len(out), "bytes; sha256", hashlib.sha256(out).hexdigest())
