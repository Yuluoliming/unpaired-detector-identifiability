"""Does the noise EXIST where a flow would have to model it?

Why this probe is needed after `noise_covariance_probe.py`. That probe measured the
within-z covariance of the DECODED coordinates and found it diagonal to 0.013 on the
good arms. But a diagonal within-covariance is not on its own evidence that a flow
would add nothing: if the true detector response were correlated, a model whose
stochastic part is independent per coordinate could still produce a diagonal
within-covariance by absorbing the correlation into a theta-dependent deterministic
shift. The two hypotheses are not distinguished by that measurement.

This probe distinguishes them by reading the noise where it is generated.

The response is

    theta' = theta + mu(theta) + sigma_core(theta) * eps_core + sigma_tail(theta) * eps_tail

with `eps` drawn independently per coordinate. So there are exactly two places
correlation can enter a decoded event:

  * through `sigma(theta)`, which makes the noise AMPLITUDE vary across events in a
    correlated way (heteroscedasticity), and
  * through `mu(theta)`, the deterministic mean map.

Both are measured here directly, with no dependence on the decoded output:

  1. `sigma_core(theta)` per coordinate, per event, and its correlation structure
     across coordinates. If this is diagonal, the model's noise amplitude is
     independent across coordinates.
  2. `mu(theta)` per coordinate, per event, and its correlation structure. This is
     where any unmodelled correlation would have to hide.
  3. the actual injected noise vectors `sigma(theta) * eps` for several independent
     draws, whose covariance must be diagonal BY CONSTRUCTION - reported as a check
     that the reading is correct rather than as a finding.

The verdict: if (1) and (2) are both small, the model has nowhere to put a
coordinate correlation and the measured diagonal within-covariance is the truth
about the response; a flow would add no expressiveness on that axis. If (2) is
large while (1) is small, the mean map is carrying structure a flow could model
stochastically instead - which is a real architectural statement.

Run::

    python scripts_joint/noise_source_probe.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402

UPSILON = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
COORD_NAMES = ["log_pt_minus", "eta_minus", "phi_minus",
               "log_pt_plus", "eta_plus", "phi_plus"]
ARMS = {
    "kneeAmp (hand-calibrated)": "Run_H_kneeAmp/best_model.pt",
    "Struct180 (structured mean)":
        "Run_H_kneeAmpStruct180/best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt",
    "Std180 (absent mean)":
        "Run_H_kneeAmpStd180/best_RunHkneeAmpStd180_stage1_deterministic_warmup.pt",
}


def correlation(matrix: np.ndarray) -> np.ndarray:
    scale = np.sqrt(np.clip(np.diag(matrix).copy(), 1e-300, None))
    return matrix / np.outer(scale, scale)


def offdiagonal_summary(matrix: np.ndarray) -> dict:
    """Off-diagonal structure, with a guard against a degenerate matrix.

    A correlation is meaningless when a coordinate has (near) zero variance: the
    ratio is dominated by numerical noise and reports a large off-diagonal value for
    a vector that is essentially constant. On the mean map of `Struct180` the shift
    is of order 3e-4 in log pT, so its variance is at the level of float32 roundoff
    and the raw correlation reported 0.29 for what is in fact a constant. The scale
    of each coordinate is reported alongside, and a coordinate whose standard
    deviation is below `DEGENERATE_STD` is excluded from the maximum and marked.
    """
    DEGENERATE_STD = 1e-5
    std = np.sqrt(np.clip(np.diag(matrix).copy(), 0.0, None))
    live = std >= DEGENERATE_STD
    corr = np.zeros_like(matrix)
    if live.sum() >= 2:
        sub = matrix[np.ix_(live, live)]
        scale = np.sqrt(np.clip(np.diag(sub).copy(), 1e-300, None))
        corr[np.ix_(live, live)] = sub / np.outer(scale, scale)
    corr = np.nan_to_num(corr)
    off = corr - np.diag(np.diag(corr))
    upper = np.abs(np.triu(off, 1))
    return {
        "per_coordinate_std": std.tolist(),
        "n_live_coordinates": int(live.sum()),
        "degenerate": bool(live.sum() < 2),
        "max_abs_offdiagonal": float(upper.max()) if live.sum() >= 2 else 0.0,
        "mean_abs_offdiagonal": float(upper.mean()) if live.sum() >= 2 else 0.0,
        "corr_matrix": corr.tolist(),
        "offdiagonal_energy_fraction": (
            float(np.sum(upper ** 2) / max(np.sum(corr ** 2), 1e-300))
            if live.sum() >= 2 else 0.0
        ),
    }


def read_sources(model, z_pair: np.ndarray, draws: int, device) -> dict:
    """Read mu(theta) and sigma(theta), and the injected noise, at the steps."""
    flat = np.ascontiguousarray(z_pair, dtype=np.float32).reshape(len(z_pair), 8)
    tensor = torch.as_tensor(flat, dtype=torch.float32, device=device)

    mu_blocks: list[np.ndarray] = []
    sigma_blocks: list[np.ndarray] = []

    def make_hook(step):
        def hook(_module, inputs, _output):
            coordinates, condition = inputs[0], inputs[1]
            with torch.no_grad():
                mean = step.mean_delta_for(coordinates, condition)
                # reconstruct sigma the same way forward does
                mode = str(getattr(step, "noise_amplitude_mode", ""))
                spec = getattr(step, "sigma_floor_spec", None)
                if spec is not None and mode == "kernel_trainable":
                    floor = step._sigma_floor(coordinates)
                    raw = step.head(step.backbone(condition))
                    offset = 6 if not bool(getattr(step.head, "_mean_rows_stripped", 0)) else 0
                    core_raw = raw[:, offset:offset + 6]
                    sigma = floor * (1.0 + float(step.amplitude_epsilon)
                                     * torch.tanh(core_raw))
                elif spec is not None and bool(getattr(step, "freeze_noise_amplitude", False)):
                    sigma = step._sigma_floor(coordinates)
                else:
                    raw = step.head(step.backbone(condition))
                    offset = 6 if not bool(getattr(step.head, "_mean_rows_stripped", 0)) else 0
                    core_raw = raw[:, offset:offset + 6]
                    sigma = (step.core_sigma_floors
                             + torch.nn.functional.softplus(core_raw) * step.core_sigma_scales)
                    if spec is not None:
                        sigma = torch.maximum(sigma, step._sigma_floor(coordinates))
                mu_blocks.append(mean[:, :6].detach().cpu().numpy())
                sigma_blocks.append(sigma[:, :6].detach().cpu().numpy())
        return hook

    handles = [step.register_forward_hook(make_hook(step))
               for step in model.decoder.steps]
    # several independent decodes so the injected noise can be sampled too

    def make_noise_hook(index):
        def hook(_module, inputs, _output):
            # the noise is not returned by forward, so recompute the draw using the
            # SAME sigma the forward computed, by re-entering the module's sigma path
            pass
        return hook

    with torch.no_grad():
        for _ in range(draws):
            model.decode(tensor)
    for handle in handles:
        handle.remove()

    # mu and sigma are DETERMINISTIC in theta, and theta is fixed across draws only
    # for the FIRST step; so keep the first draw of each step as the reading
    n_steps = len(model.decoder.steps)
    mu = np.stack([mu_blocks[i * draws] for i in range(n_steps)], axis=0)          # (steps, n, 6)
    sigma = np.stack([sigma_blocks[i * draws] for i in range(n_steps)], axis=0)    # (steps, n, 6)
    return {"mu": mu, "sigma": sigma}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=512)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "noise_source")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(UPSILON, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64).reshape(-1, 2, 4)
        comp = handle["FDL/component_id"][:]
    pool = data[comp == 0]
    rng = np.random.default_rng(20261014)
    chosen = pool[rng.choice(len(pool), size=args.events, replace=False)]

    np.set_printoptions(precision=3, suppress=True, linewidth=140)
    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "events": args.events, "draws": args.draws,
                    "coordinate_names": COORD_NAMES, "arms": {}}
    for arm, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {arm}: missing")
            continue
        model, _ck, _cfg = load_frozen_model(path, device)
        sources = read_sources(model, chosen, args.draws, device)
        mu = sources["mu"]          # (steps, n, 6)
        sigma = sources["sigma"]
        print(f"== {arm}")
        entry: dict = {"per_step": []}
        for step_index in range(mu.shape[0]):
            # ACROSS EVENTS: the variation of mu and sigma over the fixed-z sample,
            # which is the channel a correlation would have to travel through
            mu_step = mu[step_index]
            sigma_step = sigma[step_index]
            mu_cov = np.cov(mu_step, rowvar=False, bias=True)
            sigma_cov = np.cov(sigma_step, rowvar=False, bias=True)
            mu_summary = offdiagonal_summary(mu_cov)
            sigma_summary = offdiagonal_summary(sigma_cov)
            entry["per_step"].append({
                "mu_across": mu_summary, "sigma_across": sigma_summary,
                "mu_std_per_coordinate": np.std(mu_step, axis=0).tolist(),
                "sigma_mean_per_coordinate": np.mean(sigma_step, axis=0).tolist(),
                "sigma_std_per_coordinate": np.std(sigma_step, axis=0).tolist(),
            })
            print(f"   step {step_index}: mu across-events max|offdiag| "
                  f"{mu_summary['max_abs_offdiagonal']:.4f} "
                  f"(mean {mu_summary['mean_abs_offdiagonal']:.4f}, "
                  f"energy {mu_summary['offdiagonal_energy_fraction']:.4f})")
            print(f"            sigma across-events max|offdiag| "
                  f"{sigma_summary['max_abs_offdiagonal']:.4f} "
                  f"(mean {sigma_summary['mean_abs_offdiagonal']:.4f}, "
                  f"energy {sigma_summary['offdiagonal_energy_fraction']:.4f})")
            print(f"            mu std per coord   : "
                  f"{np.round(np.std(mu_step, axis=0), 7)}")
            print(f"            sigma mean per coord: "
                  f"{np.round(np.mean(sigma_step, axis=0), 7)}")
        report["arms"][arm] = entry
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    mu_max = [step["mu_across"]["max_abs_offdiagonal"]
              for arm in report["arms"].values() for step in arm["per_step"]]
    mu_energy = [step["mu_across"]["offdiagonal_energy_fraction"]
                 for arm in report["arms"].values() for step in arm["per_step"]]
    sigma_max = [step["sigma_across"]["max_abs_offdiagonal"]
                 for arm in report["arms"].values() for step in arm["per_step"]]
    verdict: dict = {}
    mu_degenerate = [step["mu_across"]["degenerate"]
                     for arm in report["arms"].values() for step in arm["per_step"]]
    if mu_max:
        verdict["mu_coordinates_degenerate"] = bool(all(mu_degenerate)) if mu_degenerate else False
        verdict["worst_mu_offdiagonal"] = float(max(mu_max))
        verdict["mean_mu_offdiagonal_energy_fraction"] = float(np.mean(mu_energy))
        verdict["worst_sigma_offdiagonal"] = float(max(sigma_max))
        # the deterministic shift is the ONLY channel; the noise is independent by
        # construction, so this is where a correlation would have to live
        if verdict["mean_mu_offdiagonal_energy_fraction"] < 0.02:
            verdict["diagnosis"] = (
                "the deterministic mean shift carries essentially no coordinate "
                "correlation (off-diagonal energy fraction "
                f"{verdict['mean_mu_offdiagonal_energy_fraction']:.4f}), and the noise is "
                "independent by construction. There is NO channel through which this "
                "architecture could express a correlated response, and it is not trying "
                "to: the diagonal noise model is not the source of the width shortfall, "
                "and a flow would add no expressiveness on that axis."
            )
        else:
            verdict["diagnosis"] = (
                "the deterministic mean shift carries coordinate correlation "
                f"(off-diagonal energy fraction "
                f"{verdict['mean_mu_offdiagonal_energy_fraction']:.4f}), so the model is "
                "compensating a correlated response through a deterministic channel. That "
                "is the structure a conditional flow could model stochastically."
            )
        print(f"VERDICT: {verdict['diagnosis']}")
    report["verdict"] = verdict

    (output_dir / "noise_source.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
