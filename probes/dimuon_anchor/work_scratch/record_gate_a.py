"""Record that gate A failed, and what it implies.

The plan was to promote "the simulator is systematically 2-8% narrow" to the paper's
headline, on the evidence that every arm's median ratio sits below 1. Measuring the
per-arm mean deviation instead of the median shows the arms disagree in SIGN:

    delivered +2.1%, seed1 -4.0%, seed2 +2.2%, prior truth -9.9%,
    held-out data -1.6%, held-out prior -8.9%, tail0.04 +3.7%, tail0.08 +4.1%

a 14-point span, five times a single arm's standard error. The medians are all below
1 because the ratio distribution is left-skewed, not because the simulator is
systematically narrow.

Consequence: no summary statistic of the closure is stable at the percent level.
That is a stronger version of the paper's existing thesis, and it is recorded here
rather than being smoothed over.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_deficit.json").read_text(encoding="utf-8"))

arms = D["arms"]
means = {k: v["mean"] for k, v in arms.items()}
medians = {k: v["median"] for k, v in arms.items()}

rep = {
    "gate_a": "FAIL",
    "why": ("the per-arm mean deviation ranges from -9.9% to +4.1%, so the arms do "
            "not agree even on the sign. The median is below 1 in every arm because "
            "the ratio distribution is left-skewed, not because the simulator is "
            "systematically narrow."),
    "per_arm_mean_deficit": means,
    "per_arm_median_ratio": {k: 1.0 + v for k, v in medians.items()},
    "span_pp": {"mean": (max(means.values()) - min(means.values())) * 100,
                "median": (max(medians.values()) - min(medians.values())) * 100},
    "typical_sem_pp": D["per_arm_sem_median"] * 100,
    "span_over_sem": (max(means.values()) - min(means.values())) / D["per_arm_sem_median"],
    "withdrawn": "the claim that the simulator is systematically 2-8% narrow",
    "what_this_means": (
        "no summary statistic of the closure -- pass count, mean ratio, or median "
        "ratio -- is stable across legitimate analysis choices at the percent level. "
        "The closure therefore cannot be used to state the simulator's accuracy. "
        "What remains measurable is the identifiability analysis, the instrument's own "
        "bias, and the Z ablation, none of which depend on the closure being precise."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gate_a_verdict.json").write_text(json.dumps(rep, indent=1),
                                                     encoding="utf-8")
print("gate A: FAIL")
print(f"  mean deficit span {rep['span_pp']['mean']:.1f} pp, "
      f"{rep['span_over_sem']:.1f}x the typical standard error")
print("  the 'systematically narrow' claim is withdrawn")
print("wrote results/ml/gate_a_verdict.json")
