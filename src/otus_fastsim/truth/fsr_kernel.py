# -*- coding: utf-8 -*-
"""Final-state-radiation (FSR) kernel for truth muon pairs (T8a U3).

Physics definition (fixed in advance, task book section 2 U3)
-------------------------------------------------------------
Work in the rest frame of the pre-radiation muon pair (b1 + b2).  This pair
four-momentum is the onia four-momentum of the generator, so the frame is also
the onium rest frame; it is obtained from the pair itself, which is what the
E-chain has (no onium four-momentum is needed).

For muon i = 1, 2 of one event:

* x_i = |p_after,i| / |p_before,i| in that rest frame,
* z_i = unit vector of the pre-radiation muon momentum,
* dtheta_i = angle between the post-radiation momentum and z_i,
* dphi_i = azimuth of the post-radiation momentum around z_i, measured from
  xhat_i = normalise(n - (n . z_i) z_i), where n is the direction of the pair
  momentum in the laboratory frame (the boost axis, so the same direction in
  the rest frame); yhat_i = z_i x xhat_i; if the projection is degenerate
  (n parallel to z_i) the fallback axis is z_i x lab_z (or z_i x lab_x if that
  is also degenerate).

A kernel entry is (x1, dtheta1, dphi1, x2, dtheta2, dphi2) with the generator
event weight.  Entries are grouped in the pre-registered onium pT bins
[0, 8) [8, 15) [15, inf) GeV (the dimuon pT of the pair); the Z kernel is not
binned in pT.

Applying an entry to a reconstructed pair
-----------------------------------------
1. boost both muons into the rest frame of the pair (mu1 + mu2),
2. for each muon keep its direction reference frame (xhat_i, yhat_i, z_i)
   built exactly as above from the reconstructed pair,
3. scale |p| by x_i and rotate to (dtheta_i, dphi_i),
4. boost back to the laboratory frame.

x = 1 with dtheta = 0 is therefore an exact identity.

Data file
---------
The kernel samples are stored in work/priors/fsr_v2/fsr_kernel_v1.npz
(git-ignored), written by code/t8a_u3_extract.py and summarised in
verify/T8a/U3_kernel.json.  Keys are <state>__<variant>_bin<b>_<field> with
fields x1 dth1 dphi1 x2 dth2 dphi2 weight; <state> is 443, 100443, 553 or 23;
the nominal variant is <variant> = onia (onium rest frame, no acceptance).
Kinematic fields are float32, weights float64.
"""
from __future__ import annotations

import os

import numpy as np

__all__ = [
    "PT_EDGES",
    "STATE_KEYS",
    "VARIANTS",
    "FsrKernel",
    "edges_pt",
    "kernel_path",
    "load",
    "n_eff",
]

#: Pre-registered onium pT bin edges in GeV (U3).
PT_EDGES = np.array([0.0, 8.0, 15.0, np.inf])

#: Resonance name -> key prefix used in the kernel npz file.
STATE_KEYS = {"jpsi": "443", "psi2s": "100443", "ups1s": "553", "z": "23"}

#: Variants fixed by U3: nominal (binned), single (one bin), noMPI (only if the
#: pT dependence is shown to come from MPI interactions).
VARIANTS = ("nominal", "single", "noMPI")

FIELDS = ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")


def edges_pt():
    """Copy of the onium pT bin edges in GeV."""
    return PT_EDGES.copy()


def kernel_path():
    """Path of the U3 kernel file (env OTUS_FASTSIM_FSR_KERNEL wins)."""
    env = os.environ.get("OTUS_FASTSIM_FSR_KERNEL")
    if env:
        return env
    from ..paths import priors_root

    return os.path.join(priors_root(), "fsr_v2", "fsr_kernel_v1.npz")


def bins_of(onia_pt, edges=None):
    """0-based pT bin index of each onia pT (values outside are clipped)."""
    e = PT_EDGES if edges is None else np.asarray(edges, dtype=np.float64)
    pt = np.asarray(onia_pt, dtype=np.float64)
    return np.clip(np.searchsorted(e, pt, side="right") - 1, 0, len(e) - 2)


def n_eff(weights):
    """Effective count (sum w)^2 / sum w^2 of a weight array."""
    w = np.asarray(weights, dtype=np.float64)
    return float(w.sum() ** 2 / max(float((w * w).sum()), 1e-300))


def load(path=None, state="jpsi", variant="nominal", pt_edges=None):
    """Load one kernel variant for one resonance from the U3 kernel file."""
    return FsrKernel.load(path=path, state=state, variant=variant, pt_edges=pt_edges)


class FsrKernel:
    """Sampling and application of the measured FSR kernel.

    Parameters
    ----------
    bins : list of dict
        One dict per pT bin with the FIELDS arrays and 'weight'; bin 0 is the
        lowest pT bin.  A kernel with a single dict is the 'single' variant.
    pt_edges : array-like, optional
        Bin edges (only used by bins_of); defaults to PT_EDGES.
    state, variant : str
        Bookkeeping labels copied into meta.
    """

    def __init__(self, bins, pt_edges=None, state="jpsi", variant="nominal", meta=None):
        if not bins:
            raise ValueError("kernel needs at least one bin")
        self.bins = []
        for b in bins:
            d = {k: np.asarray(b[k], dtype=np.float64) for k in FIELDS}
            d["weight"] = np.asarray(b["weight"], dtype=np.float64)
            self.bins.append(d)
        for b in self.bins:
            n = b["weight"].size
            if any(b[f].shape != (n,) for f in FIELDS):
                raise ValueError("inconsistent kernel array lengths")
        self.pt_edges = np.array(PT_EDGES if pt_edges is None else pt_edges, dtype=np.float64)
        self.state = state
        self.variant = variant
        self.meta = dict(meta or {})

    # -- construction -------------------------------------------------------
    @classmethod
    def from_npz(cls, npz, state="jpsi", variant="nominal", pt_edges=None):
        """Build a kernel from an opened npz mapping (see module docstring)."""
        key = STATE_KEYS.get(state, state)
        prefix = key + "__"
        if variant in ("nominal", "single"):
            vname = "onia"
        elif variant == "noMPI":
            vname = "nompi"
        else:
            raise ValueError("unknown variant %r" % (variant,))
        bins = []
        b = 0
        while True:
            kk = "%s%s_bin%d_x1" % (prefix, vname, b)
            if kk not in npz:
                break
            bins.append({f: npz["%s%s_bin%d_%s" % (prefix, vname, b, f)] for f in FIELDS + ("weight",)})
            b += 1
        if not bins:
            raise KeyError("no kernel arrays for state=%r variant=%r" % (state, variant))
        if variant == "single" and len(bins) > 1:
            bins = [{f: np.concatenate([d[f] for d in bins]) for f in FIELDS + ("weight",)}]
        return cls(bins, pt_edges=pt_edges, state=state, variant=variant)

    @classmethod
    def load(cls, path=None, state="jpsi", variant="nominal", pt_edges=None):
        """Load one kernel variant from the U3 kernel file (classmethod form of load())."""
        p = kernel_path() if path is None else path
        with np.load(p, allow_pickle=False) as npz:
            return cls.from_npz(npz, state=state, variant=variant, pt_edges=pt_edges)

    # -- description --------------------------------------------------------
    def n_eff(self):
        """Effective entry count per bin, (sum w)^2 / sum w^2."""
        return np.array([n_eff(b["weight"]) for b in self.bins])

    def bins_of(self, onia_pt):
        """Bin index of each onia pT (0 for single-bin kernels)."""
        if len(self.bins) == 1:
            return np.zeros(np.size(onia_pt), dtype=np.int64)
        return bins_of(onia_pt, self.pt_edges)

    def __repr__(self):
        return "<FsrKernel state=%r variant=%r bins=%d n_eff=%s>" % (
            self.state, self.variant, len(self.bins),
            np.round(self.n_eff()).astype(int).tolist())

    # -- sampling -----------------------------------------------------------
    def sample(self, onia_pt, size=None, rng=None):
        """Draw kernel entries, one per requested event.

        Parameters
        ----------
        onia_pt : scalar or array-like
            Onia pT used to pick the bin (ignored for a single-bin kernel).
        size : int, optional
            Number of entries; defaults to the number of pT values.
        rng : numpy.random.Generator, optional
            Random generator; a fresh default_rng() is used when omitted.

        Returns
        -------
        entries : ndarray, shape (size, 6)
            Columns x1, dtheta1, dphi1, x2, dtheta2, dphi2.
        """
        rng = np.random.default_rng() if rng is None else rng
        pt = np.atleast_1d(np.asarray(onia_pt, dtype=np.float64))
        n = int(pt.size if size is None else size)
        if n <= 0:
            return np.empty((0, len(FIELDS)))
        if len(self.bins) == 1:
            bidx = np.zeros(n, dtype=np.int64)
        elif pt.size == 1:
            bidx = self.bins_of(pt[:1])
            bidx = np.repeat(bidx, n)
        elif pt.size == n:
            bidx = self.bins_of(pt)
        else:
            raise ValueError("onia_pt must be scalar or have length size")
        out = np.empty((n, len(FIELDS)))
        for b in np.unique(bidx):
            m = bidx == b
            w = self.bins[int(b)]["weight"]
            if w.size == 0:
                raise ValueError(
                    "kernel %r bin %d has no entries (BLOCKED, N_eff below the 2e4 target); "
                    "use variant='single' for pairs in this pT bin" % (self.state, int(b)))
            take = rng.choice(w.size, size=int(m.sum()), p=w / w.sum())
            for j, f in enumerate(FIELDS):
                out[m, j] = self.bins[int(b)][f][take]
        return out

    # -- application --------------------------------------------------------
    def apply_entries(self, mu1, mu2, entries):
        """Apply kernel entries to reconstructed muon pairs.

        Parameters
        ----------
        mu1, mu2 : array-like, shape (N, 4)
            Muon four-vectors (e, px, py, pz); the pair rest frame is the rest
            frame of mu1 + mu2.
        entries : array-like, shape (N, 6)
            Columns x1, dtheta1, dphi1, x2, dtheta2, dphi2.

        Returns
        -------
        (mu1_new, mu2_new) : two ndarray of shape (N, 4)
        """
        v1 = np.atleast_2d(np.asarray(mu1, dtype=np.float64))
        v2 = np.atleast_2d(np.asarray(mu2, dtype=np.float64))
        ent = np.atleast_2d(np.asarray(entries, dtype=np.float64))
        if v1.shape[0] != v2.shape[0] or v1.shape[0] != ent.shape[0]:
            raise ValueError("mu1, mu2 and entries must have the same length")
        if ent.shape[1] != len(FIELDS):
            raise ValueError("entries must have 6 columns")
        P = v1 + v2
        pvec = P[:, 1:4]
        pmag = np.sqrt(np.sum(pvec * pvec, axis=1))
        nhat = np.where(pmag[:, None] > 1e-12, pvec / np.maximum(pmag, 1e-12)[:, None],
                        np.array([0.0, 0.0, 1.0]))
        beta = pvec / np.maximum(P[:, 0], 1e-12)[:, None]
        b2 = np.sum(beta * beta, axis=1)
        gamma = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-12))
        r1 = _boost(v1, beta, gamma, -1.0)
        r2 = _boost(v2, beta, gamma, -1.0)
        o1 = _apply_one(r1, nhat, ent[:, 0:3])
        o2 = _apply_one(r2, nhat, ent[:, 3:6])
        out1 = _boost(o1, beta, gamma, +1.0)
        out2 = _boost(o2, beta, gamma, +1.0)
        # x = 1 with zero angles is an exact identity (module docstring).  Copy
        # the input rows instead of relying on the boost round trip, whose
        # floating-point residual is ~1e-10 in the laboratory frame; this keeps
        # the identity exact bitwise, which the T8a-r3 ladder tests rely on.
        ident = ((ent[:, 0] == 1.0) & (ent[:, 1] == 0.0)
                 & (ent[:, 3] == 1.0) & (ent[:, 4] == 0.0))
        if np.any(ident):
            out1[ident] = v1[ident]
            out2[ident] = v2[ident]
        return out1, out2

    def apply(self, mu1, mu2, onia_pt, rng=None):
        """Sample entries for each pair and apply them (see sample)."""
        v1 = np.atleast_2d(np.asarray(mu1, dtype=np.float64))
        ent = self.sample(onia_pt, size=v1.shape[0], rng=rng)
        return self.apply_entries(v1, mu2, ent)


def _boost(v, beta, gamma, sign):
    """Exact boost of (N,4) four-vectors; sign=-1 lab->rest, +1 rest->lab."""
    pv = v[:, 1:4]
    e = v[:, 0]
    b2 = np.sum(beta * beta, axis=1)
    bdotp = np.sum(beta * pv, axis=1)
    coef = (gamma - 1.0) * bdotp / np.maximum(b2, 1e-24)
    out = np.empty_like(v)
    out[:, 0] = gamma * (e + sign * bdotp)
    out[:, 1:4] = pv + (coef + sign * gamma * e)[:, None] * beta
    return out


def _apply_one(r, nhat, ent):
    """Scale/rotate muons in the pair rest frame (internal helper)."""
    pv = r[:, 1:4]
    pmag = np.sqrt(np.sum(pv * pv, axis=1))
    z = pv / np.maximum(pmag, 1e-12)[:, None]
    nz = np.sum(nhat * z, axis=1)
    perp = nhat - nz[:, None] * z
    norm = np.sqrt(np.sum(perp * perp, axis=1))
    fallback = norm < 1e-9
    if np.any(fallback):
        alt = np.cross(z[fallback], np.array([0.0, 0.0, 1.0]))
        alt2 = np.cross(z[fallback], np.array([1.0, 0.0, 0.0]))
        bad = np.sqrt(np.sum(alt * alt, axis=1)) < 1e-9
        alt[bad] = alt2[bad]
        perp = perp.copy()
        perp[fallback] = alt
        norm = np.sqrt(np.sum(perp * perp, axis=1))
    xhat = perp / np.maximum(norm, 1e-12)[:, None]
    yhat = np.cross(z, xhat)
    x, dth, dphi = ent[:, 0], ent[:, 1], ent[:, 2]
    sth = np.sin(dth)
    direction = (sth * np.cos(dphi))[:, None] * xhat \
        + (sth * np.sin(dphi))[:, None] * yhat + np.cos(dth)[:, None] * z
    mass2 = np.maximum(r[:, 0] ** 2 - pmag ** 2, 0.0)
    pnew = x[:, None] * pmag[:, None] * direction
    out = np.empty_like(r)
    out[:, 1:4] = pnew
    out[:, 0] = np.sqrt(np.sum(pnew * pnew, axis=1) + mass2)
    return out
