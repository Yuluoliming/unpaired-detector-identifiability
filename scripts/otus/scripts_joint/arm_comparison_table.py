"""The comparison table: which model actually improved what.

Purpose, and it is step 1's deliverable. After the audit of 2026-10-15 the project had no
single table it could trust: the injected amplitudes in `mean_map_pair_read.py` and nine
other scripts read the wrong head columns for two arms, `mean_map_pair_read.py` silently
fell back to `best_model.pt` when a requested epoch was absent, and per-run noise-budget
reports consumed whichever prior the reference config named. This builds one table from
the measurements that survived, with each column stating what it is read from so a
contaminated number cannot hide among clean ones.

Columns, and where each comes from:

  peak / CMS        the component-resolved 1S fit, `upsilon_component_response.json`,
                    Delphes-free and independent of the head layout. The width column.
  position          median-minus-CMS-fit of the decoded 1S, same file. The mass-scale
                    column, and the one that separates the mean-map failure modes.
  injected sigma    recomputed HERE through `noise_layout.read_sigma`, which is validated
                    against the empirically measured injected noise to 3 %.
  mean-map form     read from `config.resolved.json` per arm.

The table is printed sorted by mean-map form, because that is the axis the position column
turns out to follow, and then by width.

Run::

    python scripts_joint/arm_comparison_table.py --device cuda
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
from noise_layout import architecture_report, read_sigma  # noqa: E402

UPSILON = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
CMS_RESPONSE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "upsilon_component_response"
CMS_1S = 0.084416

# arm label -> (run directory, checkpoint that the reference readout used)
ARMS: dict[str, tuple[str, str]] = {
    "kernel +10% (hand-calibrated)": ("Run_H_kneeAmp", "best_model.pt"),
    "no map (MEANOFF)": ("Run_H_kneeStdMEANOFF", "best_model.pt"),
    "kernel trainable (AmpTrain)": ("Run_H_kneeAmpTrain", "best_model.pt"),
    "free MLP (kneeStd)": ("Run_H_kneeStd",
                           "best_RunHkneeStd_stage1_deterministic_warmup.pt"),
    "structured (STRUCT2)": ("Run_H_kneeStdSTRUCT2", "best_model.pt"),
    "learned-3 (LEARNED3)": ("Run_H_kneeStdLEARNED3", "best_model.pt"),
    "kernel refit (kneeShape)": ("Run_H_kneeShape", "best_model.pt"),
    "anchor w=1 (Anchor)": ("Run_H_kneeAmpAnchor", "best_model.pt"),
    "anchor w=20 (AnchorStrong)": ("Run_H_kneeAmpAnchorStrong", "best_model.pt"),
    "anchor RMS (AnchorRMS)": ("Run_H_kneeAmpAnchorRMS", "best_model.pt"),
    "discriminator (GAN)": ("Run_H_kneeAmpGAN", "best_model.pt"),
    "encoder cycle (Cycle)": ("Run_H_kneeAmpCycle", "best_model.pt"),
    "MeanOn (free mean, 180 ep)": ("Run_H_kneeAmpMeanOn",
                                   "best_RunHkneeAmpMeanOn_stage1_deterministic_warmup.pt"),
    "Struct180 (structured mean, 180 ep)": ("Run_H_kneeAmpStruct180",
                                            "best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt"),
    "Std180 (absent mean, 180 ep)": ("Run_H_kneeAmpStd180",
                                     "best_RunHkneeAmpStd180_stage1_deterministic_warmup.pt"),
}


def _resolved_model(run: str) -> dict:
    for name in ("config.resolved.json",):
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / name
        if path.exists():
            return (json.loads(path.read_text(encoding="utf-8")).get("model") or {})
    return {}


def mean_map_form(run: str) -> str:
    """Read the DECODER's mean form from the resolved config.

    `mean_mode` is a model-wide default and `disable_mean_map` can be set at the top
    level, so a raw config read misses the inherited value: `Run_H_kneeAmpStruct180`
    declares `mean_mode: structured_decoder_only` and no `disable_mean_map`, and reading
    the raw file classified it as ABSENT until this was fixed.
    """
    model = _resolved_model(run)
    if not model:
        return "unknown"
    mode = str(model.get("mean_mode", "neural"))
    if mode in ("structured", "structured_decoder_only", "structured_decoder_learned"):
        return "STRUCTURED"
    if bool(model.get("disable_mean_map")):
        return "ABSENT"
    return "FREE"


def noise_mode(run: str) -> str:
    model = _resolved_model(run)
    if not model:
        return "?"
    overrides = model.get("decoder_noise_overrides") or {}
    mode = model.get("noise_amplitude_mode")
    if mode:
        return str(mode)
    return "kernel_frozen" if overrides.get("freeze_noise_amplitude") else "<unset>"


def measure_sigma(model, sample: np.ndarray, device) -> float | None:
    """Total injected per-muon sigma, both steps in quadrature, via the shared reader."""
    flat = torch.as_tensor(
        np.ascontiguousarray(sample, dtype=np.float32).reshape(-1, 8),
        dtype=torch.float32, device=device,
    )
    captured: dict[int, float] = {}
    handles = []
    for index, step in enumerate(model.decoder.steps):
        def make(idx, module):
            def hook(_module, inputs, _output):
                with torch.no_grad():
                    sigma = read_sigma(module, inputs[0], inputs[1])
                captured[idx] = float(sigma[:, 0].pow(2).mean().sqrt().cpu())
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    if not captured:
        return None
    return float(np.sqrt(sum(value ** 2 for value in captured.values())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "arm_comparison")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    response = json.loads((CMS_RESPONSE / "component_response.json").read_text(encoding="utf-8"))

    def response_block(run: str) -> dict:
        """Look the arm up by its RUN DIRECTORY, not by its display label.

        The label strings in `component_response.json` were written when each arm was
        added and several were later shortened here, so a label-keyed lookup silently
        returned nothing for `kneeAmp`, `MeanOn`, `Struct180` and `Std180` - the four
        arms whose width is most load-bearing. Every entry carries a `checkpoint` path,
        and that is the stable key.
        """
        for block in (response.get("arms") or {}).values():
            checkpoint = str(block.get("checkpoint") or "")
            if f"/{run}/" in checkpoint.replace("\\", "/"):
                return block
        return {}

    with h5py.File(UPSILON, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64).reshape(-1, 2, 4)
        comp = handle["FDL/component_id"][:]
    sample = data[comp == 0][: args.events]

    rows = []
    for label, (run, checkpoint) in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / checkpoint
        if not path.exists():
            print(f"  {label}: missing checkpoint")
            continue
        block = response_block(run)
        prior = (block.get("priors") or {}).get("continuumReweighted") or {}
        fit = prior.get("signal_component_fit") or {}
        peak = fit.get("sigma_gev")
        position = prior.get("signal_median_minus_cms_fit_mev")
        model, _ck, _cfg = load_frozen_model(path, device)
        sigma = measure_sigma(model, sample, device)
        arch = architecture_report(model)["decoder_steps"][0]
        rows.append({
            "arm": label, "run": run, "checkpoint": checkpoint,
            "epoch": block.get("global_epoch"),
            "mean_map": mean_map_form(run), "noise_mode": noise_mode(run),
            "head": f"{arch['head_type']}({arch['head_rows']})",
            "sigma_offset": arch["sigma_offset"],
            "peak_gev": peak, "peak_over_cms": (peak / CMS_1S) if peak else None,
            "position_mev": position,
            "injected_sigma": sigma,
        })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = {"ABSENT": 0, "STRUCTURED": 1, "FREE": 2, "unknown": 3}
    rows.sort(key=lambda r: (order.get(r["mean_map"], 9), r["peak_over_cms"] or 9))

    print(f"\n{'arm':<36}{'mean map':<12}{'noise':<18}{'head':<14}"
          f"{'peak/CMS':>9}{'position':>10}{'sigma_l':>10}")
    for row in rows:
        print(f"{row['arm']:<36}{row['mean_map']:<12}{row['noise_mode']:<18}"
              f"{row['head']:<14}"
              f"{(row['peak_over_cms'] if row['peak_over_cms'] else float('nan')):>9.3f}"
              f"{(row['position_mev'] if row['position_mev'] is not None else float('nan')):>10.2f}"
              f"{(row['injected_sigma'] if row['injected_sigma'] else float('nan')):>10.5f}")

    # ---- what the table says, stated as the columns allow ---------------------
    by_form: dict[str, list[dict]] = {}
    for row in rows:
        by_form.setdefault(row["mean_map"], []).append(row)
    print("\nmean-map form against the mass scale:")
    for form, block in sorted(by_form.items(), key=lambda kv: order.get(kv[0], 9)):
        positions = [r["position_mev"] for r in block if r["position_mev"] is not None]
        widths = [r["peak_over_cms"] for r in block if r["peak_over_cms"]]
        if not positions:
            continue
        print(f"  {form:<12} n={len(block):<3} |position| max {max(abs(p) for p in positions):>7.2f} MeV"
              f" | mean {np.mean([abs(p) for p in positions]):>6.2f}"
              f" | peak/CMS {min(widths):.3f}-{max(widths):.3f}")

    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "cms_1s_gev": CMS_1S, "rows": rows,
              "note": "injected sigma recomputed through noise_layout.read_sigma, "
                      "validated against the empirical injected noise to 3 %; peak and "
                      "position come from the fit and are independent of the head layout"}
    (output_dir / "arm_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
