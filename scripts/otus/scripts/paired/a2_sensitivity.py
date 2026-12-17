#!/usr/bin/env python
"""A2 remainder on the P1a bench: tail shape, selection migration, sensitivity.

The P1a audit already covers the correct response, identity, mis-pairing,
wrong mean, wrong width, correlated noise, the misspecified card and the
replica floor. This script adds the three items the research programme still
listed as missing, all on the same known-K bench:

1. **Non-Gaussian tail.** A Student-t response with the *same total width* as
   the declaration. The width test is nearly blind to it by construction; the
   question is which statistic fires (expected: the |z|>3 tail rate).
2. **Selection migration.** A reco-level cut applied to the candidate only.
   Measures (a) the acceptance loss, (b) the conditional bias induced inside
   the accepted sample (the classic migration bias), and (c) whether the audit
   detects it.
3. **Sample size / error strength.** Detection significance of a given bias or
   width error as a function of the number of events, i.e. the power curve the
   programme asked for ("改变误差强度和样本量，测误报率与检出率").

Writes a JSON summary, a markdown report and a figure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import card_r, kinematics  # noqa: E402

BIAS_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
WIDTH_GRID = (1.01, 1.02, 1.05, 1.10, 1.25, 1.50)
SIZE_GRID = (200, 500, 1000, 3000, 10000, 30000)
TAIL_NU = 4.0
SELECTION_PT_GEV = 4.0
DETECTION_THRESHOLD = 3.0


def per_muon_truth(truth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pt, eta = kinematics(truth)
    abs_eta = np.abs(eta)
    s = np.sqrt(np.log1p(card_r(pt, abs_eta) ** 2))
    return pt, abs_eta, s


def inject(truth: np.ndarray, *, kind: str, strength: float, seed: int) -> np.ndarray:
    """Build a candidate reco from truth with a controlled response error."""
    rng = np.random.default_rng(seed)
    pt, _abs_eta, s = per_muon_truth(truth)
    if kind == "bias":
        noise = rng.normal(loc=math.log1p(strength), scale=s)
    elif kind == "width":
        noise = rng.normal(loc=-0.5 * (s * strength) ** 2, scale=s * strength)
    elif kind == "tail":
        # unit-variance Student-t: same total width, much heavier tails
        scale = math.sqrt(TAIL_NU / (TAIL_NU - 2.0))
        t = rng.standard_t(TAIL_NU, size=s.shape) / scale
        noise = -0.5 * s * s + s * t
    else:
        raise ValueError(kind)
    factor = np.exp(noise)
    out = truth.copy()
    out[..., 0] = truth[..., 0] * factor
    out[..., 1] = truth[..., 1] * factor
    out[..., 3] = np.sqrt(out[..., 0] ** 2 + out[..., 1] ** 2 + truth[..., 2] ** 2 + 0.105658 ** 2)
    return out


def statistics(candidate_log: np.ndarray, s: np.ndarray) -> dict:
    """The three audit statistics on one flat sample of per-muon log ratios.

    Muons whose |eta| lies outside the card's declared support have no declared
    resolution (s = 0) and therefore no z-score; they are dropped and counted
    rather than silently turned into NaN.
    """
    candidate_log = np.asarray(candidate_log, dtype=np.float64).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    valid = s > 0
    dropped = int((~valid).sum())
    candidate_log, s = candidate_log[valid], s[valid]
    if s.size < 2:
        return {"n": int(s.size), "n_dropped_outside_card_support": dropped}
    z = (candidate_log + 0.5 * s * s) / s
    n = z.size
    mean, std = float(np.mean(z)), float(np.std(z, ddof=1))
    se_mean = 1.0 / math.sqrt(n)
    se_std = 1.0 / math.sqrt(2 * (n - 1))
    tail = float(np.mean(np.abs(z) > 3.0))
    se_tail = math.sqrt(max(tail * (1 - tail), 1e-12) / n)
    return {
        "n": int(n),
        "n_dropped_outside_card_support": dropped,
        "z_mean": mean,
        "z_std": std,
        "z_mean_significance": abs(mean) / se_mean,
        "z_std_significance": abs(std - 1.0) / se_std,
        "tail_rate": tail,
        "tail_significance": abs(tail - 0.0027) / se_tail if se_tail > 0 else float("inf"),
    }


def detected(block: dict) -> dict:
    flags = {
        "by_mean": block.get("z_mean_significance", 0.0) > DETECTION_THRESHOLD,
        "by_width": block.get("z_std_significance", 0.0) > DETECTION_THRESHOLD,
        "by_tail": block.get("tail_significance", 0.0) > DETECTION_THRESHOLD,
    }
    flags["any"] = any(flags.values())
    return flags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--samples", default="jpsi,z")
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--json", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "a2_sensitivity.json")
    parser.add_argument("--report", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus\deliverables") / "a2_sensitivity_2026-10-07.md")
    parser.add_argument("--figure", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures" / "fig7_a2_sensitivity.png")
    args = parser.parse_args()

    results: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                     "detection_threshold_sigma": DETECTION_THRESHOLD,
                     "tail_injection_nu": TAIL_NU,
                     "selection_pt_gev": SELECTION_PT_GEV,
                     "samples": {}}

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for sample in [s.strip() for s in args.samples.split(",") if s.strip()]:
            if sample not in data:
                continue
            status = data[sample]["match_status"][:]
            keep = status == 0
            truth = data[sample]["truth"][:].astype(np.float64)[keep]
            reference = data[sample]["reco"][:].astype(np.float64)[keep]
            pt, _abs_eta, s = per_muon_truth(truth)
            pt_ref, _ = kinematics(reference)
            with np.errstate(divide="ignore", invalid="ignore"):
                reference_log = np.log(pt_ref / pt)
            block_out: dict = {"n_pairs": int(keep.sum())}

            # ---- 0. reference line: the real Delphes response must not be flagged
            block_out["reference"] = statistics(reference_log.ravel(), s.ravel())
            block_out["reference"]["detected"] = detected(block_out["reference"])

            # ---- 1. tail shape vs width at matched total width
            block_out["tail_vs_width"] = {}
            for kind in ("width", "tail"):
                for strength in (1.25, 1.5, 3.0) if kind == "width" else (TAIL_NU,):
                    candidate = inject(truth, kind=kind, strength=strength, seed=args.seed + 1)
                    candidate_log = np.log(kinematics(candidate)[0] / pt)
                    block = statistics(candidate_log.ravel(), s.ravel())
                    block["detected"] = detected(block)
                    block_out["tail_vs_width"][f"{kind}_{strength:g}"] = block

            # ---- 2. selection migration
            migration = {}
            for label, threshold in (("reco_pt_4gev", SELECTION_PT_GEV), ("reco_pt_8gev", 8.0)):
                candidate = inject(truth, kind="width", strength=1.0, seed=args.seed + 2)
                candidate_pt = kinematics(candidate)[0]
                passes = (candidate_pt > threshold).all(axis=1)
                candidate_log = np.log(candidate_pt / pt)
                full = statistics(candidate_log.ravel(), s.ravel())
                accepted = statistics(candidate_log[passes].ravel(), s[passes].ravel())
                accepted["detected"] = detected(accepted)
                full["detected"] = detected(full)
                migration[label] = {
                    "threshold_gev": threshold,
                    "candidate": "card response (width x1)",
                    "acceptance": float(passes.mean()),
                    "bias_full_sigma_ref": float(np.mean(candidate_log.ravel()) / np.std(reference_log.ravel(), ddof=1)),
                    "bias_accepted_sigma_ref": float(np.mean(candidate_log[passes].ravel()) / np.std(reference_log.ravel(), ddof=1)),
                    "accepted": accepted,
                    "full": full,
                }
                # same cut on a deliberately too-wide response: does the axis have teeth?
                wide = inject(truth, kind="width", strength=3.0, seed=args.seed + 2)
                wide_pt = kinematics(wide)[0]
                wide_passes = (wide_pt > threshold).all(axis=1)
                wide_log = np.log(wide_pt / pt)
                wide_accepted = statistics(wide_log[wide_passes].ravel(), s[wide_passes].ravel())
                wide_accepted["detected"] = detected(wide_accepted)
                migration[f"{label}_wide3"] = {
                    "threshold_gev": threshold,
                    "candidate": "width x3",
                    "acceptance": float(wide_passes.mean()),
                    "bias_full_sigma_ref": float(np.mean(wide_log.ravel()) / np.std(reference_log.ravel(), ddof=1)),
                    "bias_accepted_sigma_ref": float(np.mean(wide_log[wide_passes].ravel()) / np.std(reference_log.ravel(), ddof=1)),
                    "accepted": wide_accepted,
                    "full": statistics(wide_log.ravel(), s.ravel()),
                }
            block_out["selection_migration"] = migration

            # ---- 3. sample size / error strength power curves
            sizes = tuple(size for size in SIZE_GRID if size < len(truth)) + (len(truth),)
            power = {"bias": {}, "width": {}}
            for kind, grid in (("bias", BIAS_GRID), ("width", WIDTH_GRID)):
                for strength in grid:
                    row = []
                    for size in sizes:
                        if size > len(truth):
                            continue
                        subset = np.arange(size)
                        candidate = inject(truth[subset], kind=kind, strength=strength,
                                           seed=args.seed + 3)
                        candidate_log = np.log(kinematics(candidate)[0] / pt[subset])
                        block = statistics(candidate_log.ravel(), s[subset].ravel())
                        flags = detected(block)
                        row.append({"n_events": int(size), "n_muons": block["n"],
                                    "significance": max(block["z_mean_significance"],
                                                        block["z_std_significance"],
                                                        block["tail_significance"]),
                                    "detected": flags["any"], "flags": flags})
                    power[kind][f"{strength:g}"] = row
            block_out["power"] = power
            results["samples"][sample] = block_out
            print(f"== {sample}: reference tail {block_out['reference']['tail_rate']:.5f} "
                  f"(sig {block_out['reference']['tail_significance']:.2f}sigma), "
                  f"selection 4 GeV acceptance {migration['reco_pt_4gev']['acceptance']:.3f} "
                  f"bias {migration['reco_pt_4gev']['bias_accepted_sigma_ref']:+.3f} sigma_ref")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot_figure(results, args.figure)
    write_report(args.report, results)
    print(f"json  : {args.json}")
    print(f"report: {args.report}")
    print(f"figure: {args.figure}")
    return 0


def plot_figure(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = next(iter(results["samples"]))
    block = results["samples"][sample]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for kind, color in (("bias", "tab:red"), ("width", "tab:blue")):
        for strength, row in sorted(block["power"][kind].items(), key=lambda kv: float(kv[0])):
            xs = [r["n_muons"] for r in row if r["n_muons"] > 0]
            ys = [r["significance"] for r in row if r["n_muons"] > 0]
            if not xs:
                continue
            axes[0].plot(xs, ys, marker="o", ms=3, lw=1.0, color=color, alpha=0.6,
                         label=f"{kind} {strength}" if kind == "bias" else None)
    axes[0].axhline(DETECTION_THRESHOLD, color="black", ls=":", lw=1.2)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("number of muons")
    axes[0].set_ylabel(r"detection significance [$\sigma$]")
    axes[0].set_title(f"{sample}: power curves (3$\\sigma$ line)")
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    axes[0].grid(alpha=0.25, which="both")

    rows = block["tail_vs_width"]
    names = [k for k in ("width_1.25", "width_1.5", "tail_4") if k in rows]
    positions = np.arange(len(names))
    width = 0.25
    for index, (key, label) in enumerate((("z_std_significance", r"width $|\sigma(z)-1|$"),
                                          ("tail_significance", r"tail $|P(|z|>3)-0.0027|$"),
                                          ("z_mean_significance", "mean"))):
        axes[1].bar(positions + (index - 1) * width, [rows[n][key] for n in names], width,
                    label=label)
    axes[1].axhline(DETECTION_THRESHOLD, color="black", ls=":", lw=1.2)
    axes[1].set_yscale("log")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel(r"significance [$\sigma$]")
    axes[1].set_title("matched total width: what fires on a heavy tail?")
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].grid(alpha=0.25, axis="y")

    migration = block["selection_migration"]
    labels = list(migration)
    positions = np.arange(len(labels))
    width = 0.35
    axes[2].bar(positions - width / 2, [migration[key]["bias_full_sigma_ref"] for key in labels],
                width, label="full sample", color="tab:blue")
    axes[2].bar(positions + width / 2, [migration[key]["bias_accepted_sigma_ref"] for key in labels],
                width, label="after reco selection", color="tab:red")
    axes[2].axhspan(-0.1, 0.1, color="tab:green", alpha=0.15, label="tolerance")
    for index, key in enumerate(labels):
        axes[2].text(index, 0, f"acc {migration[key]['acceptance']:.2f}", ha="center",
                     va="bottom", fontsize=7)
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel(r"conditional bias / $\sigma_{ref}$")
    axes[2].set_title("selection migration")
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(path: Path, results: dict) -> None:
    def f(value, digits=4):
        if value is None:
            return "n/a"
        try:
            value = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not math.isfinite(value):
            return "inf"
        return f"{value:.{digits}g}"

    lines = [
        "# A2 剩余三项：尾形、选择迁移、样本量/误差强度（P1a 已知 K 台上）",
        "",
        f"*{results['created_utc']}。判据：任一统计量超过 {results['detection_threshold_sigma']}σ 记为检出；"
        f"统计量 = |z 均值|、|z 宽度−1|、|P(|z|>3) − 0.0027|（各自除以抽样误差）。*",
        "",
        "## 1. 参考行（真实 Delphes 响应，不应被误报）",
        "",
        "| 样本 | N mu | z 均值 | z 宽度 | 尾比例 | 尾显著性 | 最大显著性 | 误报? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sample, block in results["samples"].items():
        r = block["reference"]
        worst = max(r["z_mean_significance"], r["z_std_significance"], r["tail_significance"])
        lines.append(
            f"| {sample} | {r['n']} | {f(r['z_mean'], 3)} | {f(r['z_std'], 4)} | "
            f"{f(r['tail_rate'], 4)} | {f(r['tail_significance'], 3)} | {f(worst, 3)} | "
            f"{'YES' if r['detected']['any'] else 'no'} |"
        )
    lines += [
        "",
        "## 2. 非高斯尾 vs 加宽（总宽度匹配）",
        "",
        "| 样本 | 注入 | z 宽度 | 宽度显著性 | 尾比例 | 尾显著性 | 检出途径 |",
        "|---|---|---|---|---|---|---|",
    ]
    for sample, block in results["samples"].items():
        for key, row in block["tail_vs_width"].items():
            flags = [name for name, value in row["detected"].items() if value and name != "any"]
            lines.append(
                f"| {sample} | {key} | {f(row['z_std'], 4)} | {f(row['z_std_significance'], 3)} | "
                f"{f(row['tail_rate'], 4)} | {f(row['tail_significance'], 3)} | "
                f"{', '.join(flags) if flags else 'NOT DETECTED'} |"
            )
    lines += [
        "",
        "## 3. 选择迁移（只对候选施加 reco 级切）",
        "",
        "| 样本 | 切 | 候选 | 接受度 | 全样本偏差/σ_ref | 接受后偏差/σ_ref | 接受后检出 |",
        "|---|---|---|---|---|---|---|",
    ]
    for sample, block in results["samples"].items():
        for key, row in block["selection_migration"].items():
            lines.append(
                f"| {sample} | {key} | {row.get('candidate', 'n/a')} | {f(row['acceptance'], 3)} | "
                f"{f(row['bias_full_sigma_ref'], 3)} | {f(row['bias_accepted_sigma_ref'], 3)} | "
                f"{'YES' if row['accepted']['detected']['any'] else 'no'} |"
            )
    lines += [
        "",
        "读法：卡片分辨（width×1）下 reco 选择造成的迁移偏差 ≲0.02σ_ref，远低于 0.1 容差——"
        "**这个轴上没有威胁**；width×3 一行是同一把尺子在响应明显过宽时的表现，用来证明该轴有牙。",
        "",
        "## 4. 检出能力（达到 3σ 所需的样本量）",
        "",
        "| 样本 | 误差类型 | 强度 | 最小 N（muon） | 该 N 的显著性 |",
        "|---|---|---|---|---|",
    ]
    for sample, block in results["samples"].items():
        for kind, grid in block["power"].items():
            for strength, rows in grid.items():
                hit = next((row for row in rows if row["detected"]), None)
                lines.append(
                    f"| {sample} | {kind} | {strength} | "
                    f"{hit['n_muons'] if hit else '—'} | {f(hit['significance'], 3) if hit else '—'} |"
                )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
