#!/usr/bin/env python
"""The mean-map control: compare the pair on the 1S peak at a common epoch.

The pre-declared read of `cms_Joint_runH_kneeAmpMeanOn.yaml` is that the pair is
compared once BOTH arms pass a given epoch, so the comparison is made at matched
training rather than at matched wall-clock. This script requires the requested
epoch to have an exact, per-arm epoch-tagged checkpoint and writes that
checkpoint's identity into the output; a missing epoch is a hard error (it used
to fall back to `best_model.pt`, silently mislabelling the read - memory.md
section 1.72 F). The delivered 1S peak is measured with the same estimator the
programme uses.

The two arms differ in exactly one field - `disable_mean_map` - so any difference in
the delivered width is attributable to the mean map rather than to the schedule, the
amplitude parameterisation or the data.

Run::

    python scripts_joint/mean_map_pair_read.py --epoch 60 --device cuda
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


try:
    from noise_layout import sigma_offset as noise_sigma_offset
except ImportError:  # scripts_joint/ added directly to sys.path
    from noise_layout import sigma_offset as noise_sigma_offset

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
CMS_PEAK_GEV = 0.084416
FIT_WINDOW = (9.00, 9.90)
BIN_MEV = 20.0
TARGET_SIGMA_L = 0.012796

PAIR = {
    "mean map ON": "Run_H_kneeAmpMeanOn",
    "mean map STRIPPED": "Run_H_kneeAmpStd180",
}
# The corners that already existed, for context in the same table.
REFERENCE = {
    "kneeAmpTrain (stripped, 20 ep, stage 1 only)": "Run_H_kneeAmpTrain",
    "kneeAmp (hand-calibrated reference)": "Run_H_kneeAmp",
    "kneeStd (mean map on, amplitude FROZEN, 180 ep)": "Run_H_kneeStd",
}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    squared = total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> tuple[float, float]:
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))
    guess = float(x[np.argmax(y)])
    span = float(x[-1] - x[0])

    def solve(mu, sigma):
        columns = [np.exp(-0.5 * ((x - mu) / sigma) ** 2), np.ones_like(x), x - guess]
        matrix = np.stack(columns, axis=1) * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(matrix, y * weight, rcond=None)
        residual = matrix @ coefficients - y * weight
        return float(residual @ residual)

    best = None
    for mu in np.linspace(guess - 0.10 * span, guess + 0.10 * span, 41):
        for sigma in np.linspace(0.02 * span, 0.30 * span, 45):
            chi2 = solve(mu, sigma)
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma)
    chi2, mu, sigma = best
    for mu2 in np.linspace(mu - 0.01 * span, mu + 0.01 * span, 9):
        for s2 in np.linspace(max(sigma - 0.01 * span, 1e-5), sigma + 0.01 * span, 9):
            value = solve(mu2, s2)
            if value < chi2:
                chi2, mu, sigma = value, mu2, s2
    return float(sigma), float(chi2) / max(len(x) - 3, 1)


def decode_pairs(model, values: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 8)
    blocks = []
    for start in range(0, len(flat), batch):
        block = flat[start:start + batch]
        tensor = torch.as_tensor(block, dtype=torch.float32, device=device)
        with torch.no_grad():
            decoded = model.decode(tensor).detach().cpu().numpy()
        blocks.append(decoded.reshape(len(block), 2, 4))
    return np.concatenate(blocks, axis=0)


def injected_sigma(model, sample: np.ndarray, device) -> float:
    flat = torch.as_tensor(
        np.ascontiguousarray(sample, dtype=np.float32).reshape(-1, 8),
        dtype=torch.float32, device=device,
    )
    captured: dict[int, np.ndarray] = {}
    handles = []
    for index, step in enumerate(model.decoder.steps):
        def make(idx, module):
            def hook(_m, inputs, _o):
                coordinates, condition = inputs[0], inputs[1]
                with torch.no_grad():
                    floor = module._sigma_floor(coordinates)
                    mode = str(getattr(module, "noise_amplitude_mode", ""))
                    if mode == "kernel_trainable":
                        _sig_off = noise_sigma_offset(module.head)
                        raw = module.head(module.backbone(condition))[:, _sig_off:_sig_off + 6]
                        sigma = floor * (1.0 + float(module.amplitude_epsilon)
                                         * torch.tanh(raw))
                    else:
                        sigma = floor
                captured[idx] = sigma[:, 0].detach().cpu().numpy()
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    return float(np.sqrt(sum(np.mean(captured[i] ** 2) for i in sorted(captured))))


def epochs_reached(run: str) -> int:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / "history.json"
    if not path.exists():
        return 0
    return len(json.loads(path.read_text(encoding="utf-8")))


def resolve_epoch_checkpoint(directory: Path, epoch: int) -> Path:
    """The single checkpoint written for ``epoch``, or a hard error.

    The previous implementation fell back to ``best_model.pt`` / ``last_model.pt``
    when no epoch-tagged file existed, which silently mislabelled a matched-epoch
    read (memory.md section 1.72 F): the global-best epochs of the 180-epoch arms
    are 160/60/150, not the requested epoch. A missing or ambiguous epoch is now
    an error, never a substitution.
    """
    if epoch is None:
        raise ValueError("resolve_epoch_checkpoint requires an integer epoch")
    tagged = sorted(directory.glob(f"*epoch{int(epoch)}*.pt"))
    if not tagged:
        raise FileNotFoundError(
            f"no epoch-tagged checkpoint for epoch {int(epoch)} in {directory}; "
            "refusing to substitute best_model.pt / last_model.pt "
            "(memory.md section 1.72 F)"
        )
    if len(tagged) > 1:
        raise RuntimeError(
            f"ambiguous epoch {int(epoch)}: {[path.name for path in tagged]}; "
            "exactly one checkpoint must match"
        )
    return tagged[0]


def checkpoint_for(run: str, epoch: int) -> Path:
    """Strict per-run wrapper: an epoch-tagged checkpoint or a hard error."""
    return resolve_epoch_checkpoint(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run, epoch)


def measure(label: str, run: str, all_data: np.ndarray, edges: np.ndarray,
            device, in_signal: np.ndarray, epoch: int) -> dict:
    """Decode the WHOLE prior, then measure the 1S component in the decoded space.

    Selecting the component AFTER decoding is what makes component mixing visible;
    selecting before decoding hides it by construction. The checkpoint is resolved
    for the REQUESTED epoch and its identity is written into the returned row.
    """
    path = checkpoint_for(run, epoch)
    model, checkpoint, _config = load_frozen_model(path, device)
    stage = (checkpoint.get("stage") or {}) if isinstance(checkpoint, dict) else {}
    stage_name = stage.get("name") if isinstance(stage, dict) else None
    # the injected sigma is a property of the decoder's noise, read on the signal
    injected = injected_sigma(model, all_data[in_signal], device)
    decoded = decode_pairs(model, all_data, device)
    decoded_mass = np.asarray(mass_of(decoded)).reshape(-1)
    sig = decoded_mass[in_signal]
    counts, _ = np.histogram(decoded_mass, bins=edges)
    peak, chi2 = gaussian_plus_line(counts, edges)
    window = (decoded_mass >= FIT_WINDOW[0]) & (decoded_mass <= FIT_WINDOW[1])
    purity = float(np.mean(in_signal[window])) if window.any() else float("nan")
    retention = float(np.mean(window[in_signal])) if in_signal.any() else float("nan")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"label": label, "run": run,
            "checkpoint": path.name, "checkpoint_path": str(path),
            "requested_epoch": int(epoch),
            "checkpoint_global_epoch": checkpoint.get("global_epoch"),
            "checkpoint_stage": stage_name,
            "injected": injected, "injected_over_target": injected / TARGET_SIGMA_L,
            "peak_gev": peak, "peak_over_cms": peak / CMS_PEAK_GEV,
            "chi2_per_dof": chi2, "median_mass_gev": float(np.median(decoded_mass)),
            "signal_only_peak_gev": (float(np.std(sig)) if len(sig) else float("nan")),
            "purity": purity, "retention": retention,
            "K_peak_over_injected": peak / injected if injected else float("nan")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", type=int, default=60,
                        help="the pre-declared common epoch; both arms must have reached it")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=150000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_pair")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("epochs reached:")
    for label, run in PAIR.items():
        print(f"  {label:<22} {run:<24} {epochs_reached(run)}")
    common = min(epochs_reached(run) for run in PAIR.values())
    for label, run in REFERENCE.items():
        print(f"  {label:<22} {run:<24} {epochs_reached(run)}")
    if common < args.epoch:
        print(f"\nSTOP: the pair has only reached {common} epochs, below the pre-declared "
              f"read at {args.epoch}. No read is taken.")
        return 1

    # DECODE THE WHOLE PRIOR, THEN SELECT. This is the convention
    # `upsilon_component_response_test.py` uses and it is the only one that can see
    # the decoder MOVE EVENTS BETWEEN MASS REGIONS. An earlier version of this
    # script fed only the 1S component, so the continuum was absent and the decoder
    # had nothing to mix with; it reported 0.938 for the free-mean-map arm where the
    # full-prior convention gives 2.428 with a retention of 0.066. The signal-only
    # number is a real number about a different question, and using it as the
    # primary read was an error of the kind recorded four times already: a statistic
    # taken for the quantity.
    with h5py.File(UPSILON, "r") as handle:
        all_data = handle["FDL/zData"][: args.events].astype(np.float64)
        all_component = handle["FDL/component_id"][: args.events]
    all_data = all_data.reshape(-1, 2, 4)
    in_signal = all_component == 0
    n_signal = int(in_signal.sum())
    edges = np.arange(FIT_WINDOW[0], FIT_WINDOW[1] + 1e-9, BIN_MEV / 1000.0)
    print(f"\nfull prior: {len(all_data)} events, {n_signal} of them 1S (component 0)")
    print("decoding ALL of them, then selecting by component - so component mixing "
          "is visible\n")
    print(f"paired read at epoch {args.epoch}\n")

    rows = []
    print(f"{'arm':<34}{'injected/tgt':>13}{'peak MeV':>11}{'peak/CMS':>11}"
          f"{'purity':>9}{'retention':>11}")
    for label, run in PAIR.items():
        row = measure(label, run, all_data, edges, device, in_signal, args.epoch)
        rows.append(row)
        print(f"{label:<34}{row['injected_over_target']:>13.4f}"
              f"{row['peak_gev']*1000:>11.2f}{row['peak_over_cms']:>11.4f}"
              f"{row['purity']:>9.4f}{row['retention']:>11.4f}")
    for label, run in REFERENCE.items():
        row = measure(label, run, all_data, edges, device, in_signal, args.epoch)
        row["reference"] = True
        rows.append(row)
        print(f"{label:<34}{row['injected_over_target']:>13.4f}"
              f"{row['peak_gev']*1000:>11.2f}{row['peak_over_cms']:>11.4f}"
              f"{row['purity']:>9.4f}{row['retention']:>11.4f}")

    pair = [r for r in rows if not r.get("reference")]
    verdict = {
        "epoch": args.epoch,
        "requested_epoch": int(args.epoch),
        "checkpoint_rule": (
            "exact epoch-tagged checkpoint per arm only; a missing or ambiguous "
            "epoch is a hard error (no best_model/last_model substitution)"
        ),
        "common_epochs": common,
    }
    if len(pair) == 2:
        ratio = pair[0]["peak_over_cms"] / pair[1]["peak_over_cms"]
        verdict["peak_ratio_mean_on_over_stripped"] = float(ratio)
        verdict["mean_map_is_the_widening_channel"] = bool(abs(ratio - 1.0) > 0.10)
        if abs(ratio - 1.0) <= 0.10:
            verdict["diagnosis"] = (
                f"the two arms agree to {abs(ratio-1)*100:.1f} % in delivered width, so the "
                "mean map is NOT the widening channel and the narrowing is a property of "
                "the objective after all"
            )
        else:
            verdict["diagnosis"] = (
                f"the mean map changes the delivered width by {(ratio-1)*100:+.1f} %, so it "
                "IS the channel and the narrowing of sections 1.58-1.62 is specific to the "
                "mean-map-stripped family"
            )
        print(f"\nmean map ON / STRIPPED = {ratio:.4f}")
        print(f"VERDICT: {verdict['diagnosis']}")
    verdict["rows"] = rows
    verdict["created_utc"] = datetime.now(timezone.utc).isoformat()

    (output_dir / f"pair_read_epoch{args.epoch}.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
