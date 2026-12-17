#!/usr/bin/env python
"""The mean-map control pair: two arms, one field apart, plotted against each other.

Panels, each answering a question the pair was built for:

1. **Training and validation loss against epoch**, both arms. The first place a
   difference can appear, and the arm that spends its capacity on the mean map
   should pay for it somewhere.
2. **Delivered 1S peak, both arms**, with the CMS reference and the stripped
   stage-1 arm for scale. The pre-declared primary read.
3. **Injected per-muon sigma against epoch**, read from each arm's checkpoints
   where available, so the amplitude trajectory is visible rather than inferred.
4. **Injected sigma against delivered peak**, the two new arms placed on the
   relation measured in section 1.65, with the existing corners for context. If
   the new 180-epoch points lie on the same line, the relation is about the
   injected amplitude and not about the mean map; if the mean-map-on arm sits off
   the line, the mean map is a second channel.

Run while the arms are still training: every panel degrades gracefully to whatever
checkpoints exist.

    python scripts_joint/mean_map_pair_figure.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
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
TARGET_SIGMA_L = 0.012796
FIT_WINDOW = (9.00, 9.90)
BIN_MEV = 20.0

# The pair, plus the corners that already existed.
ARMS = [
    ("mean map ON\ntrainable amplitude", "Run_H_kneeAmpMeanOn", "#2166ac", "-"),
    ("mean map STRIPPED\ntrainable amplitude", "Run_H_kneeAmpStd180", "#b2182b", "-"),
    ("mean map ON, FROZEN amplitude\n(kneeStd, 180 ep)", "Run_H_kneeStd", "#762a83", ":"),
    ("hand-calibrated reference", "Run_H_kneeAmp", "#1b7837", "--"),
    ("stripped, 20 ep\n(kneeAmpTrain)", "Run_H_kneeAmpTrain", "#7f7f7f", "-."),
]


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


def history(run: str) -> list:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / "history.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []          # a run mid-write


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(UPSILON, "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    edges = np.arange(FIT_WINDOW[0], FIT_WINDOW[1] + 1e-9, BIN_MEV / 1000.0)
    centres = 0.5 * (edges[:-1] + edges[1:])

    # ------------------------------------------------------------------ panel 1
    figure, axes = plt.subplots(figsize=(8.6, 5.4))
    for label, run, colour, style in ARMS[:2]:
        rows = history(run)
        if not rows:
            continue
        epochs = [r.get("global_epoch") for r in rows]
        train = [(r.get("train") or {}).get("loss") for r in rows]
        eval_loss = [r.get("eval_loss") for r in rows]
        clean = label.replace("\n", " ")
        axes.plot(epochs, train, style, color=colour, linewidth=1.5,
                  label=f"{clean} : train")
        axes.plot(epochs, eval_loss, style, color=colour, linewidth=1.0, alpha=0.55,
                  label=f"{clean} : eval")
    axes.set_xlabel("epoch")
    axes.set_ylabel("loss")
    axes.set_title("The pair one field apart: does the mean map cost anything?")
    axes.legend(fontsize=7.5)
    axes.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "fig1_pair_loss.png", dpi=150)
    plt.close(figure)

    # ------------------------------------------------------------- measure arms
    measured = []
    for label, run, colour, style in ARMS:
        checkpoint = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / "best_model.pt"
        if not checkpoint.exists():
            print(f"  {run}: no checkpoint, skipped")
            continue
        model, _checkpoint, _config = load_frozen_model(checkpoint, device)
        injected = injected_sigma(model, sample, device)
        decoded = decode_pairs(model, sample, device)
        masses = np.asarray(mass_of(decoded)).reshape(-1)
        counts, _ = np.histogram(masses, bins=edges)
        peak, chi2 = gaussian_plus_line(counts, edges)
        epochs = len(history(run))
        measured.append({"label": label, "run": run, "colour": colour, "style": style,
                         "injected": injected, "peak_gev": peak,
                         "peak_over_cms": peak / CMS_PEAK_GEV, "chi2_per_dof": chi2,
                         "epochs": epochs, "hist": counts})
        print(f"  {label.replace(chr(10), ' '):<44} ep={epochs:<4} "
              f"injected={injected:.6f} peak={peak*1000:6.2f} MeV "
              f"({peak/CMS_PEAK_GEV:.3f} x CMS)")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ panel 2
    if measured:
        figure, axes = plt.subplots(figsize=(9.5, 5.6))
        for row in measured:
            axes.step(centres, row["hist"], where="mid", color=row["colour"],
                      linestyle=row["style"], linewidth=1.4,
                      label=f"{row['label'].replace(chr(10), ' ')} "
                            f"({row['peak_over_cms']:.3f} x CMS)")
        axes.axvline(9.4603, color="black", linewidth=0.8, alpha=0.5)
        axes.set_yscale("log")
        axes.set_xlabel("decoded pair mass [GeV]")
        axes.set_ylabel("pairs / 20 MeV")
        axes.set_title("Delivered 1S peak: the mean-map pair against the corners")
        axes.legend(fontsize=7)
        axes.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(output_dir / "fig2_pair_peak.png", dpi=150)
        plt.close(figure)

        # -------------------------------------------------------------- panel 3
        figure, axes = plt.subplots(figsize=(7.6, 5.6))
        for row in measured:
            axes.scatter(row["injected"] / TARGET_SIGMA_L, row["peak_over_cms"], s=95,
                         color=row["colour"], zorder=3, edgecolor="black", linewidth=0.6,
                         marker="*" if row["run"] in ("Run_H_kneeAmpMeanOn",
                                                      "Run_H_kneeAmpStd180") else "o")
        axes.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
        axes.axvline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
        xs = [r["injected"] / TARGET_SIGMA_L for r in measured]
        ys = [r["peak_over_cms"] for r in measured]
        order = np.argsort(xs)
        axes.plot([xs[i] for i in order], [ys[i] for i in order], color="grey",
                  linewidth=1.0, alpha=0.5, zorder=1)
        for row in measured:
            axes.annotate(row["label"].replace("\n", " "),
                          (row["injected"] / TARGET_SIGMA_L, row["peak_over_cms"]),
                          textcoords="offset points", xytext=(8, -10), fontsize=6.5)
        if len(measured) > 2:
            r = float(np.corrcoef(xs, ys)[0, 1])
            axes.set_title(f"Is the mean map a second channel?\ncorrelation {r:.4f} "
                           f"over {len(measured)} arms (stars = the new pair)")
        axes.set_xlabel("injected per-muon resolution / target")
        axes.set_ylabel("delivered 1S peak $\\sigma$ / CMS")
        axes.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output_dir / "fig3_relation_with_pair.png", dpi=150)
        plt.close(figure)

    summary = {"arms": [{k: v for k, v in row.items() if k != "hist"} for row in measured]}
    (output_dir / "mean_map_pair_figure.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
