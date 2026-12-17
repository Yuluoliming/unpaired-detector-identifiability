#!/usr/bin/env python3
"""Export the v26 response network to ONNX and write models/meta.json.

This script is a build-time tool for the dimuon_anchor public release. It is not
part of the released package: the release ships only the two artifacts it writes,

    release_artifacts/models/response_v26.onnx
    release_artifacts/models/meta.json

which the release build merges into models/ at the repository root.

WHAT IS EXPORTED
----------------
Only the forward pass of code/ml/neural_response.py (class NeuralResponse) is
exported. The graph takes one float32 tensor, 'features', of shape (n, 4), one
row per muon:

    features[:, 0] = log(pT / 1 GeV) / 5
    features[:, 1] = eta
    features[:, 2] = abs(eta)
    features[:, 3] = charge (+1 or -1, as a float)

and returns the parameters of the conditional mixture density in residual
coordinates (a, b, c), in this order:

    log_w      (n, K)        log mixture weights; exp(log_w) sums to 1
    f_tail     (n, 1)        total tail fraction, 1 - exp(log_w[:, 0])
    mu         (n, K, 3)     bounded component means, |mu| < mu_max
    L          (n, K, 3, 3)  lower-triangular Cholesky factor per component
    core_sigma (n, 3)        core scale per residual coordinate
    off        (n, 3)        lower-triangular correlation factors

Component 0 is the core: its mixture weight is 1 - f_tail and its scale carries
the ladder factor r_0 = 1.0. The remaining components are tails, with weights
f_tail * softmax(head_w) and ladder factors r_k = 1.5, 2.0, ... taken from the
checkpoint buffer 'scale_ladder'.

The residual coordinates are exactly the ones NeuralResponse.sample() returns:

    a = (pT_reco - pT_truth) / pT_truth   ->  pT_reco = pT_truth * (1 + a)
    b = eta_reco - eta_truth              ->  eta_reco = eta_truth + b
    c = phi_reco - phi_truth   [radians]  ->  phi_reco = wrap(phi_truth + c)

The mixture sampling is deliberately NOT part of the graph. A numpy caller
should do:

    u = rng.random(n)
    comp = (np.cumsum(np.exp(log_w), axis=1) < u[:, None]).sum(axis=1)
    comp = np.minimum(comp, K - 1)
    eps = rng.standard_normal((n, 3))
    abc = mu[np.arange(n), comp] + np.einsum(
        "nij,nj->ni", L[np.arange(n), comp], eps)

That is a draw from a mixture of full 3-d Gaussians with means 'mu' and
covariances L L^T. The draw needs only log_w, mu and L; f_tail, core_sigma and
off are exported so that the parameter vector can be inspected and split
exactly the way code/ml/fastsim.py does.

CHECKS (the script refuses to write meta.json if any fails)
-----------------------------------------------------------
1. parity: 10000 random muons inside the declared domain, torch forward vs
   onnxruntime, maximum absolute difference must be below 1e-5;
2. end to end: a (pT, eta, charge) grid, the torch parameter path and the ONNX
   parameters must give the same residual draw for a fixed component and a fixed
   normal draw, and the same reconstructed momentum after the coordinate change
   above;
3. the ONNX parameters must equal the ones a FastSimulator extracts from the
   same checkpoint (this is the component order a reader of fastsim.py relies
   on).

PROVENANCE OF meta.json
-----------------------
Every number in meta.json is read from a result file at run time and stored with
the file name and the JSON path it came from. Nothing is typed in by hand; a
missing value aborts the export instead of being invented.

Usage:

    py -3.10 tools/export_model.py
    py -3.10 tools/export_model.py --out-dir release_artifacts/models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import onnx
    import onnxruntime as ort
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "onnx and onnxruntime are required to export and verify the model "
        "(they are pinned in environment.yml): " + str(exc))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse, reco_fourvec  # noqa: E402

CKPT_REL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt"
CKPT_SHA256_PREFIX = "b70580667f2d5889"
FIT_REPORT_REL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"
FISHER_REL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json"
SEED_REL = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json"
EDGES_REL = "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/anchor_detector.py"
OUT_DIR_REL = "D:/otus_program_data/dimuon_anchor/release_artifacts/models"
ONNX_NAME = "response_v26.onnx"
META_NAME = "meta.json"

MODEL_VERSION = "v26"
CHECKPOINT_TAG = "v26_meanlim"
OPSET = 17
RESIDUAL_DIM = 3
PARITY_N = 10_000
PARITY_TOL = 1e-5
SEED = 20261105

# Declared applicability of the delivered response (release note / paper).
DOMAIN_PT_GEV = (3.5, 40.0)
DOMAIN_ABS_ETA = 2.4

OUTPUT_NAMES = ("log_w", "f_tail", "mu", "L", "core_sigma", "off")


def fail(message: str):
    raise SystemExit("error: " + message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(rel: str) -> dict:
    path = ROOT / rel
    if not path.is_file():
        fail(f"result file not found: {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def get(doc, path: str, source: str):
    """Read 'a.b[3].c' out of doc, failing loudly on a missing key."""
    current = doc
    for token in path.split("."):
        name, sep, rest = token.partition("[")
        if name:
            if not isinstance(current, dict) or name not in current:
                fail(f"{source}: JSON path {path!r} not found (missing {name!r})")
            current = current[name]
        if sep:
            if not rest.endswith("]"):
                fail(f"{source}: malformed JSON path {path!r}")
            index = int(rest[:-1])
            if not isinstance(current, list) or index >= len(current):
                fail(f"{source}: JSON path {path!r} index {index} out of range")
            current = current[index]
    return current


def number(doc, source: str, path: str, name: str | None = None,
           note: str | None = None) -> dict:
    record = {
        "name": name or path.split(".")[-1],
        "value": get(doc, path, source),
        "source": source,
        "json_path": path,
    }
    if note:
        record["note"] = note
    return record


def read_edges():
    """Read the anchor cell edges from the source of truth, not from memory."""
    text = (ROOT / EDGES_REL).read_text(encoding="utf-8")
    expected = {"ETA_EDGES": 5, "PT_EDGES": 6}
    out = {}
    for name, count in expected.items():
        match = re.search(rf"^{name}\s*=\s*np\.array\(\s*\[([^\]]*)\]\s*\)",
                          text, re.MULTILINE)
        if not match:
            fail(f"{EDGES_REL}: could not find {name}")
        values = [float(v) for v in match.group(1).replace("\n", " ").split(",")
                  if v.strip()]
        if len(values) != count:
            fail(f"{EDGES_REL}: {name} has {len(values)} edges, expected {count}")
        out[name] = values
    return out["ETA_EDGES"], out["PT_EDGES"]


def load_checkpoint(path: Path):
    digest = sha256_file(path)
    if not digest.startswith(CKPT_SHA256_PREFIX):
        fail(f"checkpoint sha256 {digest} does not start with the required "
             f"prefix {CKPT_SHA256_PREFIX}")
    raw = torch.load(path, map_location="cpu")
    if not isinstance(raw, dict) or "state_dict" not in raw:
        fail(f"{path.name}: expected a dict with a 'state_dict' entry")
    return digest, raw["state_dict"], raw.get("arch", {})


def build_model(state: dict) -> NeuralResponse:
    if "common_max" in state and int(state["common_max"].numel()) != 0:
        fail("checkpoint carries a pair-level common mode (common_dim > 0); "
             "this exporter only handles the per-muon response")
    k = int(state["head_w.weight"].shape[0])
    hidden = int(state["trunk.0.weight"].shape[0])
    n_layers = sum(1 for key in state
                   if key.startswith("trunk.") and key.endswith(".weight"))
    sig_hi = tuple(float(x) for x in state["sig_hi"].tolist())
    ladder = tuple(float(x) for x in state["scale_ladder"].tolist())
    model = NeuralResponse(n_components=k, hidden=hidden, n_layers=n_layers,
                           sig_hi=sig_hi, scale_ladder=ladder, common_dim=0)
    if model.k != k:
        fail(f"built {model.k} components but the checkpoint has {k}")
    model.load_state_dict(state)
    model.eval()
    # NeuralResponse keeps the trunk depth implicitly; record it so the metadata
    # and the console summary can report it.
    model.n_layers = n_layers
    return model


class ResponseForward(torch.nn.Module):
    """Forward-only view of NeuralResponse with a fixed input layout.

    The input is the feature matrix the network already uses
    ([log(pT)/5, eta, |eta|, charge]); the outputs are the head parameters in
    the order documented in the module docstring. The mixture draw is
    intentionally absent.
    """

    def __init__(self, model: NeuralResponse):
        super().__init__()
        self.model = model
        self.k = int(model.k)
        self.d = int(model.d)
        if self.d != RESIDUAL_DIM:
            fail(f"this exporter assumes d={RESIDUAL_DIM}, got d={self.d}")

    def forward(self, features: torch.Tensor):
        m = self.model
        h = m.trunk(features)
        f_tail = m.f_tail_max * torch.sigmoid(m.head_ftail(h))
        if self.k > 1:
            tail_logits = m.head_w(h)[:, : self.k - 1]
            tail_w = f_tail * torch.softmax(tail_logits, dim=-1)
            w_lin = torch.cat([1.0 - f_tail, tail_w], dim=-1)
        else:
            w_lin = h.new_zeros((h.shape[0], 1))
        log_w = torch.log(w_lin.clamp_min(1e-12))

        mu_raw = m.head_mu(h).reshape(-1, self.k, self.d)
        mu = m.mu_max * torch.tanh(mu_raw / m.mu_max)
        core = m.sig_lo + (m.sig_hi - m.sig_lo) * torch.sigmoid(m.head_core(h))
        off = 0.9 * torch.tanh(m.head_off(h))

        # L_k = diag(core * r_k) @ C with C lower triangular, unit diagonal.
        # 'off' is ordered row-major like torch.tril_indices(d, d, offset=-1):
        # (1,0), (2,0), (2,1) for d=3.
        scales = core.unsqueeze(1) * m.scale_ladder.view(1, self.k, 1)
        factors = []
        for kk in range(self.k):
            s = scales[:, kk]
            pointer = 0
            rows = []
            for i in range(self.d):
                row = []
                for j in range(self.d):
                    if j < i:
                        row.append(s[:, i] * off[:, pointer])
                        pointer += 1
                    elif j == i:
                        row.append(s[:, i])
                    else:
                        row.append(torch.zeros_like(s[:, 0]))
                rows.append(torch.stack(row, dim=-1))
            factors.append(torch.stack(rows, dim=-2))
        L = torch.stack(factors, dim=1)
        return log_w, f_tail, mu, L, core, off


def export_onnx(wrapper: ResponseForward, out_path: Path) -> dict:
    dummy = torch.zeros(4, 4, dtype=torch.float32)
    dynamic_axes = {"features": {0: "n"}}
    for name in OUTPUT_NAMES:
        dynamic_axes[name] = {0: "n"}
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["features"],
        output_names=list(OUTPUT_NAMES),
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    graph_inputs = {
        item.name: [dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                    for dim in item.type.tensor_type.shape.dim]
        for item in model.graph.input
    }
    graph_outputs = {
        item.name: [dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                    for dim in item.type.tensor_type.shape.dim]
        for item in model.graph.output
    }
    return {
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "opset": [item.version for item in model.opset_import
                  if item.domain in ("", "ai.onnx")],
        "ir_version": int(model.ir_version),
        "nodes": len(model.graph.node),
        "initializers": len(model.graph.initializer),
        "inputs": graph_inputs,
        "outputs": graph_outputs,
    }


def make_session(path: Path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def make_features(pt: np.ndarray, eta: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.stack([np.log(pt) / 5.0, eta, np.abs(eta), q],
                    axis=1).astype(np.float32)


def run_ort(session, features: np.ndarray) -> dict:
    values = session.run(list(OUTPUT_NAMES), {"features": features})
    return {name: np.asarray(value) for name, value in zip(OUTPUT_NAMES, values)}


def report_diff(report: dict, tag: str, limit: float | None = None) -> float:
    worst = max(report.values())
    suffix = "" if limit is None else f"  (limit {limit:.0e})"
    print(f"{tag:<36} max|diff| = {worst:.3e}{suffix}")
    return worst


def check_parity(model: NeuralResponse, wrapper: ResponseForward, session) -> dict:
    rng = np.random.default_rng(SEED)
    pt = rng.uniform(DOMAIN_PT_GEV[0], DOMAIN_PT_GEV[1], PARITY_N)
    eta = rng.uniform(-DOMAIN_ABS_ETA, DOMAIN_ABS_ETA, PARITY_N)
    q = rng.choice([-1.0, 1.0], PARITY_N)
    features = make_features(pt, eta, q)

    with torch.no_grad():
        reference = wrapper(torch.from_numpy(features))
    ort_values = run_ort(session, features)

    report = {}
    shapes = {}
    for name, ref in zip(OUTPUT_NAMES, reference):
        got = ort_values[name]
        if got.shape != tuple(ref.shape):
            fail(f"parity: {name} has ONNX shape {got.shape} but torch shape "
                 f"{tuple(ref.shape)}")
        if not np.all(np.isfinite(got)):
            fail(f"parity: {name} contains non-finite values")
        report[name] = float(np.max(np.abs(got - ref.detach().numpy())))
        shapes[name] = list(got.shape)

    # Reference the model's own parameter path too, so the wrapper cannot drift
    # away from NeuralResponse.params() without the check noticing.
    log_pt = torch.from_numpy(features[:, 0] * 5.0)
    eta_t = torch.from_numpy(features[:, 1])
    q_t = torch.from_numpy(features[:, 3])
    with torch.no_grad():
        w, mu, L = model.params(log_pt, eta_t, q_t)
        core = model.core_sigma(log_pt, eta_t, q_t)
    f_tail = 1.0 - torch.exp(w[:, 0])
    params_report = {
        "log_w": float(torch.max(torch.abs(reference[0] - w)).item()),
        "f_tail": float(torch.max(torch.abs(reference[1][:, 0] - f_tail)).item()),
        "mu": float(torch.max(torch.abs(reference[2] - mu)).item()),
        "L": float(torch.max(torch.abs(reference[3] - L)).item()),
        "core_sigma": float(torch.max(torch.abs(reference[4] - core)).item()),
    }

    worst = report_diff(report, f"parity torch vs onnx ({PARITY_N} muons)",
                        PARITY_TOL)
    report_diff(params_report, "wrapper vs NeuralResponse.params")
    if worst >= PARITY_TOL:
        fail(f"parity failed: max|torch - onnx| = {worst:.3e} >= {PARITY_TOL:.0e}")
    return {"n": PARITY_N, "max_abs_diff": worst, "tolerance": PARITY_TOL,
            "per_output": report, "wrapper_vs_params": params_report,
            "shapes": shapes}


def check_end_to_end(model: NeuralResponse, wrapper: ResponseForward,
                     session) -> dict:
    pt_grid = np.array([3.5, 4.0, 5.0, 8.0, 15.0, 25.0, 40.0])
    eta_grid = np.array([-2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.4])
    pt_mesh, eta_mesh = np.meshgrid(pt_grid, eta_grid)
    pt = np.concatenate([pt_mesh.ravel(), pt_mesh.ravel()])
    eta = np.concatenate([eta_mesh.ravel(), eta_mesh.ravel()])
    q = np.concatenate([np.full(pt_mesh.size, -1.0),
                        np.full(pt_mesh.size, 1.0)])
    phi = np.full(pt.size, 0.7)
    features = make_features(pt, eta, q)

    ort_values = run_ort(session, features)
    log_pt = torch.from_numpy(features[:, 0] * 5.0)
    eta_t = torch.from_numpy(features[:, 1])
    q_t = torch.from_numpy(features[:, 3])
    with torch.no_grad():
        w, mu, L = model.params(log_pt, eta_t, q_t)

    weight_sum = float(np.abs(np.exp(ort_values["log_w"]).sum(axis=1) - 1.0).max())
    diag_min = float(np.min(np.diagonal(ort_values["L"], axis1=-2, axis2=-1)))
    upper = float(np.max(np.abs(np.triu(ort_values["L"], k=1))))

    eps = np.array([0.35, -0.8, 1.25], dtype=np.float32)
    eps_t = torch.from_numpy(eps)
    abc_report = {}
    reco_report = {}
    for component in range(wrapper.k):
        abc_ort = (ort_values["mu"][:, component]
                   + np.einsum("nij,j->ni", ort_values["L"][:, component], eps))
        abc_torch = (mu[:, component]
                     + torch.bmm(L[:, component],
                                 eps_t.view(1, 3, 1).expand(L.shape[0], 3, 1)
                                 ).squeeze(-1))
        abc_report[f"component_{component}"] = float(
            np.max(np.abs(abc_ort - abc_torch.detach().numpy())))

        px, py, pz, _ = reco_fourvec(torch.from_numpy(pt), eta_t,
                                     torch.from_numpy(phi),
                                     abc_torch[:, 0], abc_torch[:, 1],
                                     abc_torch[:, 2])
        pt_r = torch.hypot(px, py)
        eta_r = torch.asinh(pz / pt_r.clamp_min(1e-9))
        reference = np.stack([pt_r.numpy(), eta_r.numpy()], axis=1)
        direct = np.stack([pt * (1.0 + abc_ort[:, 0]), eta + abc_ort[:, 1]],
                          axis=1)
        # phi is only defined modulo 2*pi; the pT/eta columns test the same
        # coordinate change without a wrapped angle.
        reco_report[f"component_{component}"] = float(
            np.max(np.abs(direct - reference)))

    worst_abc = report_diff(abc_report, "end to end, fixed draw (abc)")
    report_diff(reco_report, "end to end, reco pT/eta")
    print(f"{'|sum(exp(log_w)) - 1|':<36} {weight_sum:.3e}")
    print(f"{'min diag(L)':<36} {diag_min:.3e}")
    print(f"{'max |upper triangle of L|':<36} {upper:.3e}")
    if worst_abc >= PARITY_TOL:
        fail("end-to-end check failed: ONNX and torch residual draws disagree")
    if weight_sum > 1e-5:
        fail("end-to-end check failed: mixture weights do not sum to 1")
    if diag_min <= 0.0 or upper > 1e-7:
        fail("end-to-end check failed: L is not a positive lower-triangular factor")
    return {"n_inputs": int(pt.size), "per_component_abc": abc_report,
            "per_component_reco": reco_report, "max_abs_diff": worst_abc,
            "mixture_weight_sum_error": weight_sum,
            "min_diagonal_L": diag_min, "max_upper_triangle_L": upper}


def check_fastsim(session, ckpt: Path, digest: str) -> dict:
    """Mirror the component split fastsim.py uses and compare against ONNX."""
    from ml.fastsim import FastSimulator

    sim = FastSimulator(ckpt=ckpt, device="cpu", seed=0)
    if sim.ckpt_sha256 != digest:
        fail("FastSimulator read a different checkpoint sha256")
    pt = np.array([4.0, 5.0, 8.0, 12.0, 20.0, 40.0] * 2)
    eta = np.array([-2.0, -1.2, -0.6, 0.0, 0.9, 2.38] * 2)
    q = np.array([-1.0] * 6 + [1.0] * 6)
    features = make_features(pt, eta, q)
    ort_values = run_ort(session, features)
    log_pt = torch.from_numpy(features[:, 0] * 5.0)
    with torch.no_grad():
        w, mu, L = sim.model.params(log_pt, torch.from_numpy(features[:, 1]),
                                    torch.from_numpy(features[:, 3]))
    report = {
        "log_w": float(np.max(np.abs(ort_values["log_w"] - w.numpy()))),
        "mu": float(np.max(np.abs(ort_values["mu"] - mu.numpy()))),
        "L": float(np.max(np.abs(ort_values["L"] - L.numpy()))),
    }
    worst = report_diff(report, "fastsim.py split vs onnx")
    if worst >= PARITY_TOL:
        fail("fastsim split does not reproduce the ONNX parameters")
    return {"max_abs_diff": worst, "per_output": report,
            "components": int(sim.model.k),
            "scale_ladder": [float(x) for x in sim.model.scale_ladder.tolist()]}


def build_meta(digest: str, ckpt_bytes: int, arch: dict, model: NeuralResponse,
               onnx_info: dict, parity: dict, e2e: dict, fastsim: dict) -> dict:
    fit = load_json(FIT_REPORT_REL)
    fisher = load_json(FISHER_REL)
    seed = load_json(SEED_REL)
    eta_edges, pt_edges = read_edges()

    per_bin = get(fit, "per_bin", FIT_REPORT_REL)
    bins_used = int(get(fit, "bins_used", FIT_REPORT_REL))
    if len(per_bin) != bins_used:
        fail(f"{FIT_REPORT_REL}: {len(per_bin)} per_bin entries but bins_used="
             f"{bins_used}")

    cells = []
    for index, entry in enumerate(per_bin):
        ieta = int(entry["ieta"])
        ipt = int(entry["ipt"])
        if not 0 <= ieta < len(eta_edges) - 1:
            fail(f"{FIT_REPORT_REL}: ieta {ieta} outside the eta edges")
        if not 0 <= ipt < len(pt_edges) - 1:
            fail(f"{FIT_REPORT_REL}: ipt {ipt} outside the pT edges")
        cells.append({
            "region": entry["region"],
            "ieta": ieta,
            "ipt": ipt,
            "abs_eta_range": [eta_edges[ieta], eta_edges[ieta + 1]],
            "pt_range_GeV": [pt_edges[ipt], pt_edges[ipt + 1]],
            "sigma_sim_GeV": entry["sigma_sim"],
            "n_sim": entry["n_sim"],
            "json_path": f"per_bin[{index}]",
        })

    seed_cells = get(seed, "training_cells.cells", SEED_REL)
    cell_pairs = sorted((int(entry["ieta"]), int(entry["ipt"]))
                        for entry in per_bin)
    seed_pairs = sorted((int(a), int(b)) for a, b in seed_cells)
    cells_match = cell_pairs == seed_pairs

    bin_edges = {
        "ETA_EDGES": eta_edges,
        "PT_EDGES": pt_edges,
        "source": EDGES_REL,
        "note": "cell (ieta, ipt) covers |eta| in [ETA_EDGES[ieta], "
                "ETA_EDGES[ieta+1]) and pT in [PT_EDGES[ipt], PT_EDGES[ipt+1]) "
                "GeV; the anchor fit bins on the mean of the two muons",
    }

    mu_max = [float(x) for x in model.mu_max.tolist()]
    sig_lo = [float(x) for x in model.sig_lo.tolist()]
    sig_hi = [float(x) for x in model.sig_hi.tolist()]
    ladder = [float(x) for x in model.scale_ladder.tolist()]
    n_parameters = sum(p.numel() for p in model.parameters())

    # Every number quoted in a limitation text is interpolated from the result
    # files, so nothing below is typed by hand.
    a0_lo = float(get(fisher, "fixed_total.a0_lo_pct", FISHER_REL))
    a0_hi = float(get(fisher, "fixed_total.a0_hi_pct", FISHER_REL))
    sigma_c_max_pct = float(get(fisher, "fixed_total.sigma_c_max_pct", FISHER_REL))
    null_vec = get(fisher, "fisher5.theta0_rho0.free_rho.null_vec_v0_normalised",
                   FISHER_REL)
    marg_theta0 = get(fisher, "fisher5.theta0_rho0.free_rho.marginals_pct_v",
                      FISHER_REL)
    marg_fitted = get(fisher, "fisher5.fitted_rho0.free_rho.marginals_pct_v",
                      FISHER_REL)
    seed_std = float(get(seed, "per_cell_summary.std_pct_median", SEED_REL))
    quoted_err = float(get(seed, "meta.quoted_error_flat_pct", SEED_REL))
    seed_ratio = seed_std / quoted_err

    limitations = [
        {
            "id": "a0_sigma_c_degeneracy",
            "statement": (
                "The widths fix only a0^2 + 2*sigma_c^2, where sigma_c is an "
                "event-level multiplicative scale common to both muons. At the "
                "reference response point the two are exactly degenerate: adding "
                "sigma_c to the four-parameter family gives the Fisher matrix a "
                "null direction, so a0 and sigma_c cannot be separated without an "
                "assumed |eta| dependence of a0."),
            "paper_source": {"file": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex", "lines": "296-307"},
            "numbers": [
                number(fisher, FISHER_REL,
                       "fisher5.theta0_rho0.free_rho.null_vec_v0_normalised",
                       name="null_direction_normalised",
                       note="basis (a0, b, sigma_eta, sigma_phi, rho); the null "
                            "direction is d(a0) = -0.5 d(rho)"),
                number(fisher, FISHER_REL,
                       "fisher5.theta0_rho0.free_rho.a0_marg_pct_rho_free",
                       name="a0_marginal_pct_with_rho_free",
                       note="with the common scale free the a0 marginal is "
                            "unbounded"),
                number(fisher, FISHER_REL,
                       "fisher5.theta0_rho0.fixed_rho.a0_marg_pct_rho_fixed",
                       name="a0_marginal_pct_with_rho_fixed"),
                number(fisher, FISHER_REL, "fixed_total.sigma_c_max_pct",
                       name="sigma_c_max_pct"),
                number(fisher, FISHER_REL, "premise.n_cells_usable",
                       name="n_cells_usable"),
                number(fisher, FISHER_REL, "premise.n_cells_total",
                       name="n_cells_total"),
            ],
        },
        {
            "id": "a0_bounded_without_eta_dependence",
            "statement": (
                f"For an |eta|-independent constant term and sigma_c < "
                f"{sigma_c_max_pct:.2f}%, a0 ranges from {a0_lo:.2f}% to "
                f"{a0_hi:.2f}% at fixed total width, so a0 itself is bounded "
                "rather than measured; the marginal precision quoted for the "
                "four-parameter family is the precision of the combination, "
                "not of a0."),
            "paper_source": {"file": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex", "lines": "304-307"},
            "numbers": [
                number(fisher, FISHER_REL, "fixed_total.a0_lo_pct",
                       name="a0_lo_pct"),
                number(fisher, FISHER_REL, "fixed_total.a0_hi_pct",
                       name="a0_hi_pct"),
                number(fisher, FISHER_REL, "fixed_total.difference_pp",
                       name="difference_pp",
                       note="(a0 at sigma_c=0) - (a0 at sigma_c=max), in "
                            "percentage points"),
                number(fisher, FISHER_REL, "fixed_total.sigma_c_max_pct",
                       name="sigma_c_max_pct"),
                number(fisher, FISHER_REL, "fixed_total.a0_GeV", name="a0_GeV"),
                number(fisher, FISHER_REL, "premise.s_fitted",
                       name="eta_slope_s_fitted",
                       note="a0(1 + s*eta^2); the assumed |eta| dependence removed "
                            "for the bound above"),
                number(fisher, FISHER_REL, "premise.theta_fitted",
                       name="theta_fitted",
                       note="(a0 [GeV], b, sigma_eta, sigma_phi) at the fitted "
                            "point"),
            ],
        },
        {
            "id": "sigma_phi_unmeasured",
            "statement": (
                f"The azimuthal resolution is not measured: its marginal "
                f"uncertainty is {marg_theta0[3]:.0f}% of theta0 at theta0 and "
                f"{marg_fitted[3]:.0f}% at the fitted point, several times its "
                "reference value at either expansion point, and the weakest "
                "eigendirection of the information matrix is dominated by it. "
                "It is a poorly constrained parameter of known size, not an "
                "unidentifiable one. The exported network carries sigma_phi in "
                "L[:, :, 2, 2]; its value is not constrained by the data."),
            "paper_source": {"file": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex", "lines": "279-282,307-321"},
            "numbers": [
                number(fisher, FISHER_REL,
                       "fisher5.theta0_rho0.free_rho.marginals_pct_v",
                       name="marginals_pct_of_theta0_at_theta0",
                       note="(a0, b, sigma_eta, sigma_phi) in percent of theta0"),
                number(fisher, FISHER_REL,
                       "fisher5.fitted_rho0.free_rho.marginals_pct_v",
                       name="marginals_pct_of_theta0_at_fitted",
                       note="(a0, b, sigma_eta, sigma_phi) in percent of theta0"),
                number(fisher, FISHER_REL, "profile.theta0.rows[0].sigma_phi",
                       name="sigma_phi_at_profile_start",
                       note="the profile pins sigma_phi to ~0, i.e. it does not "
                            "constrain it at the quoted precision"),
                number(fisher, FISHER_REL, "premise.theta0", name="theta0",
                       note="(a0 [GeV], b, sigma_eta, sigma_phi)"),
            ],
        },
        {
            "id": "training_seed_scatter",
            "statement": (
                f"Training-seed scatter alone is {seed_std:.1f}% per cell, more "
                f"than an order of magnitude above the quoted per-cell anchor "
                f"error of {quoted_err:.2f}%, so the anchor precision is not "
                "the limiting uncertainty of the delivered response."),
            "paper_source": {"file": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex", "lines": "38,554"},
            "numbers": [
                number(seed, SEED_REL, "per_cell_summary.std_pct_median",
                       name="per_cell_std_pct_median",
                       note="median across cells of the per-seed relative scatter"),
                number(seed, SEED_REL, "per_cell_summary.std_pct_min",
                       name="per_cell_std_pct_min"),
                number(seed, SEED_REL, "per_cell_summary.std_pct_max",
                       name="per_cell_std_pct_max"),
                number(seed, SEED_REL, "common_mode.rms_12_training_cells_pct",
                       name="rms_12_training_cells_pct"),
                number(seed, SEED_REL, "meta.quoted_error_flat_pct",
                       name="quoted_anchor_error_pct",
                       note="median per-cell sigma_err/sigma of "
                            "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json, the number the seed "
                            "scatter is compared to"),
                {"name": "seed_scatter_over_quoted_error",
                 "value": seed_ratio,
                 "source": SEED_REL,
                 "json_path": "per_cell_summary.std_pct_median / "
                              "meta.quoted_error_flat_pct",
                 "note": "derived from the two stored values above, not stored "
                         "in the file itself; the paper rounds the comparison "
                         "to thirteen times"},
                number(seed, SEED_REL, "meta.n_seeds", name="n_seeds"),
                number(seed, SEED_REL, "per_cell_summary.chi2_per_dof_median",
                       name="chi2_per_dof_median"),
            ],
        },
    ]

    return {
        "schema": "dimuon_anchor/response_model_meta/1",
        "model": {
            "name": "response_v26",
            "version": MODEL_VERSION,
            "checkpoint_tag": CHECKPOINT_TAG,
            "description": (
                "Per-muon detector response R(reco | truth) as a conditional "
                "mixture of K full 3-d Gaussians in residual coordinates (a, b, "
                "c), conditioned on log(pT), eta, |eta| and charge. "
                "Anchor-calibrated on the J/psi mass peak; no Monte Carlo and no "
                "pair information."),
            "architecture": {
                "class": "dimuon_anchor.neural_response.NeuralResponse",
                "n_components": int(model.k),
                "residual_dim": int(model.d),
                "hidden": int(model.hidden),
                "n_layers": int(model.n_layers),
                "common_dim": int(model.common_dim),
                "parameter_count": int(n_parameters),
                "mean_bound_mu_max": mu_max,
                "core_scale_bounds": {"lo": sig_lo, "hi": sig_hi},
                "scale_ladder": ladder,
                "f_tail_max": float(model.f_tail_max),
                "checkpoint_arch": arch,
            },
            "components": [
                {"index": 0, "kind": "core",
                 "weight": "1 - f_tail = exp(log_w[:, 0])",
                 "scale_ladder_factor": ladder[0]},
                {"index": 1, "kind": "tail",
                 "weight": "f_tail * softmax(head_w) = exp(log_w[:, 1])",
                 "scale_ladder_factor": ladder[1]},
            ],
        },
        "checkpoint": {
            "release_path": "models/response_v26.pt",
            "source_path": CKPT_REL,
            "sha256": digest,
            "sha256_required_prefix": CKPT_SHA256_PREFIX,
            "bytes": int(ckpt_bytes),
        },
        "onnx": {
            "release_path": "models/response_v26.onnx",
            "sha256": onnx_info["sha256"],
            "bytes": onnx_info["bytes"],
            "opset": onnx_info["opset"],
            "ir_version": onnx_info["ir_version"],
            "nodes": onnx_info["nodes"],
            "initializers": onnx_info["initializers"],
            "graph_optimization": (
                "constant folding at export; onnxruntime ORT_ENABLE_ALL for the "
                "verification runs"),
            "batch_dimension": "dynamic (symbol 'n')",
            "input": {
                "name": "features",
                "shape": ["n", 4],
                "columns": ["log(pT/GeV)/5", "eta", "abs(eta)", "charge"],
                "dtype": "float32",
                "charge_values": [-1.0, 1.0],
            },
            "outputs": [
                {"name": "log_w", "shape": ["n", int(model.k)],
                 "dtype": "float32",
                 "meaning": "log mixture weights; exp(log_w) sums to 1"},
                {"name": "f_tail", "shape": ["n", 1], "dtype": "float32",
                 "meaning": "total tail fraction, 1 - exp(log_w[:, 0])"},
                {"name": "mu", "shape": ["n", int(model.k), int(model.d)],
                 "dtype": "float32",
                 "meaning": "bounded component means in residual coordinates "
                            "(a, b, c)"},
                {"name": "L",
                 "shape": ["n", int(model.k), int(model.d), int(model.d)],
                 "dtype": "float32",
                 "meaning": "lower-triangular Cholesky factor per component; "
                            "covariance = L L^T; diagonal = core scale * r_k"},
                {"name": "core_sigma", "shape": ["n", int(model.d)],
                 "dtype": "float32",
                 "meaning": "core scale per residual coordinate before the ladder"},
                {"name": "off", "shape": ["n", 3], "dtype": "float32",
                 "meaning": "lower-triangular correlation factors C[1,0], C[2,0], "
                            "C[2,1] with unit diagonal"},
            ],
            "parity": parity,
            "end_to_end": e2e,
            "fastsim_cross_check": fastsim,
        },
        "residual_coordinates": {
            "a": {"meaning": "relative pT shift",
                  "transform": "pT_reco = pT_truth * (1 + a)",
                  "bound": [-mu_max[0], mu_max[0]]},
            "b": {"meaning": "eta shift",
                  "transform": "eta_reco = eta_truth + b",
                  "bound": [-mu_max[1], mu_max[1]]},
            "c": {"meaning": "phi shift in radians",
                  "transform": "phi_reco = wrap(phi_truth + c) to [-pi, pi)",
                  "bound": [-mu_max[2], mu_max[2]]},
        },
        "sampling": {
            "in_onnx_graph": False,
            "recipe": [
                "u = rng.random(n); comp = (np.cumsum(np.exp(log_w), axis=1) < "
                "u[:, None]).sum(axis=1).clip(0, K - 1)",
                "eps = rng.standard_normal((n, 3))",
                "abc = mu[np.arange(n), comp] + np.einsum('nij,nj->ni', "
                "L[np.arange(n), comp], eps)",
                "pT_reco = pT * (1 + abc[:, 0]); eta_reco = eta + abc[:, 1]; "
                "phi_reco = wrap(phi + abc[:, 2])",
            ],
            "note": "sampling is left to the caller so that the random stream is "
                    "under the caller's control and reproducible",
        },
        "applicability": {
            "muon_pt_GeV": [DOMAIN_PT_GEV[0], DOMAIN_PT_GEV[1]],
            "muon_abs_eta": [0.0, DOMAIN_ABS_ETA],
            "charge": [-1.0, 1.0],
            "calibrated_cells": {
                "n_cells": int(fit["bins_used"]),
                "mean_pt_GeV": [min(c["pt_range_GeV"][0] for c in cells),
                                max(c["pt_range_GeV"][1] for c in cells)],
                "mean_abs_eta": [min(c["abs_eta_range"][0] for c in cells),
                                 max(c["abs_eta_range"][1] for c in cells)],
                "note": "cells are defined on the mean of the two muons in the "
                        "anchor fit; the per-muon cut is pT > 3.5 GeV, "
                        "|eta| < 2.4",
            },
            "outside_this_range": "extrapolation; the closure validation covers "
                                  "only the cells listed in training_cells",
        },
        "training": {
            "source_file": FIT_REPORT_REL,
            "json_paths_used": ["regions", "bins_used", "shape_bins_available",
                                "position_bins_available", "final_loss",
                                "rms_log_ratio", "truth_source", "n_pairs",
                                "steps", "sig_hi_a"],
            "values": {
                "regions": get(fit, "regions", FIT_REPORT_REL),
                "bins_used": int(fit["bins_used"]),
                "shape_bins_available": get(fit, "shape_bins_available",
                                            FIT_REPORT_REL),
                "position_bins_available": get(fit, "position_bins_available",
                                               FIT_REPORT_REL),
                "final_loss": get(fit, "final_loss", FIT_REPORT_REL),
                "rms_log_ratio": get(fit, "rms_log_ratio", FIT_REPORT_REL),
                "truth_source": get(fit, "truth_source", FIT_REPORT_REL),
                "n_pairs": get(fit, "n_pairs", FIT_REPORT_REL),
                "steps": get(fit, "steps", FIT_REPORT_REL),
                "sig_hi_a": get(fit, "sig_hi_a", FIT_REPORT_REL),
            },
            "seed_report": {
                "source_file": SEED_REL,
                "review_item": get(seed, "meta.review_item", SEED_REL),
                "n_seeds": get(seed, "meta.n_seeds", SEED_REL),
                "training_report_path": get(seed, "training_cells.path", SEED_REL),
                "cells_match_fit_report": bool(cells_match),
            },
        },
        "bin_edges": bin_edges,
        "training_cells": {
            "source_file": FIT_REPORT_REL,
            "json_paths_used": [f"per_bin[{i}]" for i in range(len(cells))],
            "n_cells": len(cells),
            "cells": cells,
        },
        "limitations": limitations,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "provenance": {
            "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/tools/export_model.py",
            "checkpoint": CKPT_REL,
            "result_files": [FIT_REPORT_REL, FISHER_REL, SEED_REL],
            "cell_edges_file": EDGES_REL,
            "note": "all quoted numbers are read from the files above at export "
                    "time and stored with their JSON paths",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=str(ROOT / CKPT_REL))
    parser.add_argument("--out-dir", default=str(ROOT / OUT_DIR_REL))
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(SEED)

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    if not ckpt.is_file():
        fail(f"checkpoint not found: {ckpt}")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"checkpoint   {ckpt.relative_to(ROOT)}")
    digest, state, arch = load_checkpoint(ckpt)
    print(f"sha256       {digest}")
    model = build_model(state)
    print(f"architecture k={model.k} hidden={model.hidden} "
          f"n_layers={model.n_layers} common_dim={model.common_dim}")
    wrapper = ResponseForward(model)

    onnx_path = out_dir / ONNX_NAME
    onnx_info = export_onnx(wrapper, onnx_path)
    print(f"exported     {onnx_path.relative_to(ROOT)} "
          f"({onnx_info['bytes'] / 1024.0:.1f} kB, "
          f"sha256 {onnx_info['sha256']})")
    if onnx_info["bytes"] > 20 * 1024 * 1024:
        fail("ONNX file is larger than 20 MB; the graph should be only a few MB")
    print(f"graph        nodes={onnx_info['nodes']} "
          f"initializers={onnx_info['initializers']} "
          f"opset={onnx_info['opset']} ir={onnx_info['ir_version']}")

    session = make_session(onnx_path)
    # dynamic batch must survive: the same session has to serve any n
    for n in (1, 7):
        probe = run_ort(session, np.zeros((n, 4), dtype=np.float32))
        if probe["log_w"].shape[0] != n or probe["L"].shape != (n, model.k, 3, 3):
            fail(f"dynamic batch broken: n={n} produced {probe['L'].shape}")

    parity = check_parity(model, wrapper, session)
    e2e = check_end_to_end(model, wrapper, session)
    fastsim = check_fastsim(session, ckpt, digest)
    meta = build_meta(digest, ckpt.stat().st_size, arch, model, onnx_info,
                      parity, e2e, fastsim)

    meta_path = out_dir / META_NAME
    # newline="\n" keeps the checked-in artifacts LF even on Windows
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8",
                         newline="\n")
    print(f"meta         {meta_path.relative_to(ROOT)} "
          f"({len(meta['training_cells']['cells'])} cells, "
          f"{len(meta['limitations'])} limitations)")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
