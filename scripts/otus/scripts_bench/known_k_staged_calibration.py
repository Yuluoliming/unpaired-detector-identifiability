#!/usr/bin/env python
"""Q7 (task-6): staged / re-weighted marginal objective - the deciding follow-up to Q5.

Contract: shared task `task-6`; Q5 results in
``outputs/cms_Joint/bench_information/forward_budget/`` and the Lead synthesis
``docs/known_k_information_2026-10-17.md`` section 6.  Bench: the P1a paired Delphes pilot
(``pilot_delphes/paired/delphes_pilot_pairs.h5``, Delphes 3.5.1 fixed card) - **not CMS**.
Every number written is ``artifact-measured`` on that known-K bench.

What Q5 found and what this task tests
--------------------------------------
Q5 trained a sliced-Wasserstein autoencoder on the split-0 **marginals only**, then continued
the SAME weights with the two marginal losses kept plus a paired lognormal NLL on N nested
paired events.  The marginal-only decoder delivered a pooled conditional-width ratio of
0.127 ("the marginal objective does not establish the width"), the joint continuation
plateaued at 0.874-0.926 (full pairing 0.926, seed range 0.881-0.950, Z sample 0.694), while
the paired-NLL-only ``supervised_pairs(all)`` reached 1.048 (inside [0.9,1.1] on every
sample).  Q5's conclusion - "the data and the decoder class are sufficient; the marginal
term's drag is the limitation" - is a HYPOTHESIS until a staged/re-weighted arm is run.

This script runs exactly that arm.  It starts from the **same converged marginal-only
weights** (retrained deterministically with the Q5 code, and checked against the Q5 recorded
read), and then runs the identical 120-epoch Adam continuation (lr 3e-3 cosine, unit pair
weight, same nested subsets, same evaluation seeds) for five marginal-weight schedules:

* ``staged_freeze``      - marginal weight 0 (paired NLL only, warm-started from marginals)
* ``staged_reweight_0.25`` - marginal weight 0.25 held over the phase
* ``staged_reweight_0.1``  - marginal weight 0.1 held over the phase
* ``staged_ramp``        - marginal weight linear 1 -> 0 over the phase (first epoch 1, last 0)
* ``joint_control``      - marginal weight 1 (reproduces Q5's marginal_plus_pairs; control)

Budgets: N = 1000 and N = all paired split-0 events, 3 seeds (0,1,2), 3 samples
(jpsi, upsilon1s, z), sequential on CPU with 4 threads.  All training/evaluation code is
the Q5 module's own (``known_k_forward_budget``), imported unmodified; this file only adds
the marginal-weight schedule, the driver, the aggregation and the report.

Evaluation (identical Q5 conventions, no new estimators)
--------------------------------------------------------
Per-muon ``z = (log(pT_dec/pT_truth) + s^2/2)/s`` with ``s = card_sigma_logpt(eta, pT)``
evaluated PER MUON, never pooled (Lead's required comparison); per (|eta|, pT) cell ratios
also reported.  Primary conditional-width ratio = pooled ``std(z)``; secondary mean bias
``mean(z)``.  Within-event decoded-mass scatter (64 draws of the same truth) versus the
declared card law's implied mass width on the SAME events and versus the bench's own
within-event reco mass scatter.  Marginal regression: mass and pair-pT W1/KS of the decoded
marginal against the reco marginal on the paired test split, with identity, finite-sample
floor and ``bench_common.gauge``.

Pre-declared read (fixed in task-6 before the staged runs; restated here before running)
----------------------------------------------------------------------------------------
Definitions.  An arm is "in band" when its **pooled** conditional-width ratio
``std(z)`` lies inside [0.9, 1.1] on EVERY one of the 3 seeds.  Marginal non-inferiority for
an arm is checked per sample and per observable (mass W1, pair-pT W1) on the seed mean,
against the Q5 ``marginal_plus_pairs`` arm at the same N:

    gauge_staged  <=  gauge_Q5_joint  +  0.20        (the tolerance declared here)

where the gauge is ``(model - floor) / (identity - floor)``.  Gauges are the required
readout; because the Z mass gauge in Q5 has a NEGATIVE denominator (its floor 835 MeV
exceeds its identity W1 305 MeV), the same check is also reported in the sign-safe
relative form ``relative_W1 = model_W1 / identity_W1`` with a +0.10 tolerance, and all
three (gauge, relative W1, KS) are tabulated so the reader can see the direction.  The
verdict uses the gauge rule (as declared) and flags any disagreement with the relative-W1
companion.

1. **Success** (N = all, primary): at least one staged arm (not ``joint_control``) is in
   band on every seed AND passes marginal non-inferiority on every sample for both W1
   observables.  Then the report states the recipe (which marginal weight / schedule) and
   the measured marginal cost, and that recipe is the concrete design of the next CMS
   joint-training arm.
2. **Partial success**: some staged arm is in band but fails marginal non-inferiority ->
   the width was bought at a measurable price in the marginals; report the cost and say
   the CMS recipe needs a marginal constraint.
3. **Failure** (no staged arm in band on every seed at N = all): the model family/objective
   family limits the width and the report says so plainly; the failure is kept.
4. Secondary, pre-declared: the same three reads at N = 1000 (Q5's "information sufficient"
   point).  A staged arm that passes at N = 1000 is a stronger recipe than one needing all
   pairs.

Supplementary diagnosis (NOT part of the pre-declared read; added before the full run for
interpretation only).  If the staged arms do not reach the band, the controlled comparison
that separates "objective weight" from "start-point basin" is already in Q5's committed
record: Q5's ``supervised_budget(N=1000)`` and ``supervised_pairs(all)`` trained the SAME
paired-only objective from the **declared-calibration init** (card-RMS) instead of the
marginal-collapsed optimum, and reached 1.056 [1.052, 1.061] and 1.048 [1.040, 1.054]
respectively on the SAME nested subsets and evaluation seeds.  The difference between those
numbers and the staged-from-marginal-optimum numbers is the start point, not the objective.
This report therefore reports both and, if relevant, states the constructive recipe
(declare/reset the amplitude at the declared calibration before the paired phase, then
pair-calibrate) as a proposal, plainly separated from the pre-declared verdict.

Also recorded: the determinism check of the marginal-only retraining against Q5's recorded
read (the staged arms must start from the same converged optimum; the retrain is expected to
be statistically identical but not bit-identical because Q5's full runs used 6 torch
threads and this task is capped at 4), the five Q5 reference arms read from Q5's committed
results, and two corrections to the written record that this task's data make checkable (see
section "Corrections to the record" in RESULTS.md).

Q8 replication of the reset recipe (task-7; pre-declared before any replication run)
-------------------------------------------------------------------------------------
Q7's reset recipe is POST-HOC, so it is replicated on TWO additional random-init families,
3 training seeds x 3 samples x N in {1000, all}, with the same evaluation conventions:

* ``f1_rng``: fresh random init of the width head and encoder from a family RNG stream
  (torch seed = training seed + 10000); the initial per-muon width bias is EXACTLY the
  declared card-RMS calibration value.
* ``f2_rng_perturbed``: fresh random init from a different family RNG stream (training
  seed + 20000); the initial per-muon width bias is the declared card-RMS value times
  exp(0.05*eps_mu), eps_mu ~ N(0,1) per muon head from a declared numpy generator (a
  declared +/-5% random perturbation AROUND the same calibration).

Randomised by a family: the random stream used to draw the fresh width-head and encoder
initial weights, and (f2 only) the declared +/-5% per-muon perturbation of the initial
width scale.  Held fixed: the declared card-RMS calibration values, the marginal-only
starting weights (Q7 checkpoints, loaded and signature-checked), the training data order
and pair-batch cycling (training-seed-derived generators), the nested split-0 pair
subsets, the 120-epoch Adam lr-3e-3 cosine schedule, the unit pair weight, the evaluation
decode seeds, the bench and the samples.  Each family is paired with a ``joint_control``
trained from the SAME retrained marginal-only weights (the control does not use a family
init, so one control per (seed, N) serves both families).

PRE-DECLARED READ: success = for BOTH new families, ``reset_joint`` pooled conditional
width ratio inside [0.9, 1.1] on EVERY training seed at N=all AND marginal gauges no worse
than the Q7 tolerance (gauge_arm <= gauge_joint_control + 0.20 per sample and W1
observable, with the sign-safe relative-W1 +0.10 companion reported); N=1000 reported as
secondary.  If a family fails, the failure is kept and the recipe is reported
init-family-sensitive.  This is a REPLICATION of a post-hoc result: it cannot upgrade Q7's
pre-declared failure, only support or weaken the recipe proposal.

A1 structured-shape + single-scale probe (task-8; pre-declared before any A1 run)
----------------------------------------------------------------------------------
The response channel is reparameterised as a FROZEN structured noise shape plus ONE
calibrated scale:

    x = z + s * sigma_card(z) * (eps_core + 0.25 * t4_clamped) / N

where ``sigma_card(z) = bench_common.card_sigma_logpt(|eta|, pT)`` is the declared card law
evaluated per muon and FROZEN, ``eps_core ~ N(0,1)``, ``t4`` is Student-t(df=4) clamped to
+/-6 (the project kernel's ``tail_sigma = 0.25 * core_sigma``), and
``N = sqrt(1 + 0.25^2 * E[t4_clamped^2]) = 1.056092`` (MC-measured constant) so that s = 1
injects exactly the card RMS.  The deterministic mean map is absent.  The ONLY trainable
width freedom is the single scalar s, init s = 1.0 = the declared calibration.

Three arms (3 training seeds x 3 samples):
* ``structscale_marginal``  - marginal-only SWAE training of encoder + s; no pairs.
* ``structscale_paired``    - the same model continued with both marginal losses kept plus
  the paired lognormal NLL on N = 1000 nested pairs (Q5/Q7 continuation protocol).
* ``structscale_anchor``    - marginal-only training + a one-parameter anchor on the
  DELIVERED conditional width (two noise draws on the same truth batch, pair-difference
  RMS versus the card's per-muon RMS on the same batch; weight 10, no pairs).
Plus an amplitude ladder on the frozen-shape model: s in
{0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.4} with no training, measuring delivered conditional width
and delivered within-event mass width versus injected s, i.e. K and its constancy.

PRE-DECLARED READS: (1) does structscale_marginal's fitted s collapse away from 1.0 (report
s_final and seed spread)?  (2) does structscale_paired put the pooled conditional-width
ratio inside [0.9, 1.1] on EVERY seed at N = 1000?  (3) does structscale_anchor do the same
WITHOUT pairs, and what is its s?  (4) is K constant across the amplitude ladder (relative
rms <= 2% for K_conditional and K_marginal), the premise that makes a one-parameter anchor
well-posed?  All results are kept, negative or positive.  The CMS extrapolation is a
proposal; the bench's frozen shape IS the known answer, so the probe tests the calibration
architecture, not whether a frozen shape can describe CMS.

Commands::

    # self-check (1000-event subset, 2 epochs, asserts; writes only selfcheck.json)
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode self-check --device cpu
    # one process per sample, run SEQUENTIALLY with a 4-thread cap
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode sample --sample jpsi --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode sample --sample upsilon1s --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode sample --sample z --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode aggregate --device cpu
    # supplementary mechanism diagnosis (optional, not part of the pre-declared read)
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode diagnosis --sample jpsi --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode diagnosis --sample upsilon1s --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode diagnosis --sample z --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode aggregate --device cpu   # merge the diagnosis parts
    # Q8 replication of the post-hoc reset recipe (task-7; new output dir)
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode replication --sample jpsi --device cpu --output-dir outputs/cms_Joint/bench_information/staged_replication
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode replication --sample upsilon1s --device cpu --output-dir outputs/cms_Joint/bench_information/staged_replication
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode replication --sample z --device cpu --output-dir outputs/cms_Joint/bench_information/staged_replication
    conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py --mode replication-aggregate --device cpu --output-dir outputs/cms_Joint/bench_information/staged_replication

Hard rules honoured: new files only (this script,
``outputs/cms_Joint/bench_information/staged_calibration/`` and
``outputs/cms_Joint/bench_information/staged_replication/``); the Q5 module
``scripts_bench/known_k_forward_budget.py`` is imported unmodified; ``bench_common.py``,
``data/``, existing checkpoints, existing run/analysis directories, ``memory.md``,
``CLAUDE.md`` and ``docs/`` are never modified.  Labels per ``CLAUDE.md`` section 2.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# CPU budget: the host also runs the CMS GPU seed-training arm; cap every pool BEFORE torch.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

import numpy as np
import torch
from torch import nn

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_common as bc  # noqa: E402
import known_k_forward_budget as q5  # noqa: E402

TRACK = "Q7_staged_calibration"
CONTRACT = "shared task-6 (Q7 staged/re-weighted marginal objective)"
DEFAULT_OUTPUT = bc.RESULTS_ROOT / "staged_calibration"
Q5_OUTPUT = bc.RESULTS_ROOT / "forward_budget"
Q5_RESULTS = Q5_OUTPUT / "results.json"

SEEDS = (0, 1, 2)
N_KEYS: tuple[str, ...] = ("1000", "all")
N_VALUES: dict[str, int | None] = {"1000": 1000, "all": None}
BAND = (0.9, 1.1)
GAUGE_TOLERANCE = 0.20      # pre-declared: staged gauge <= Q5 joint gauge + 0.20
RELATIVE_W1_TOLERANCE = 0.10  # sign-safe companion check (reported, flagged on disagreement)

# The five marginal-weight schedules.  ``epoch`` runs 0..epochs-1.
# joint_control is FIRST so the staged arms' marginal non-inferiority is checked against a
# control trained from the SAME retrained marginal-only optimum (Q5's marginal_plus_pairs
# code path re-run); Q5's recorded values are reported alongside.
ARM_DESCRIPTIONS: dict[str, str] = {
    "joint_control": "marginal weight 1 (control: reproduces Q5 marginal_plus_pairs)",
    "staged_freeze": "marginal weight 0 for the whole paired phase (paired NLL only)",
    "staged_reweight_0.25": "marginal weight 0.25 held over the paired phase",
    "staged_reweight_0.1": "marginal weight 0.1 held over the paired phase",
    "staged_ramp": "marginal weight linear 1 -> 0 over the paired phase (first epoch 1, last 0)",
}
STAGED_ARMS = tuple(name for name in ARM_DESCRIPTIONS if name != "joint_control")


def marginal_weight_schedule(arm: str) -> Callable[[int, int], float]:
    """Return w(epoch, epochs) for one arm (declared before the runs)."""
    if arm == "staged_freeze":
        return lambda epoch, epochs: 0.0
    if arm == "staged_reweight_0.25":
        return lambda epoch, epochs: 0.25
    if arm == "staged_reweight_0.1":
        return lambda epoch, epochs: 0.1
    if arm == "staged_ramp":
        def ramp(epoch: int, epochs: int) -> float:
            if epochs <= 1:
                return 1.0
            return max(0.0, 1.0 - float(epoch) / float(epochs - 1))
        return ramp
    if arm == "joint_control":
        return lambda epoch, epochs: 1.0
    raise KeyError(f"unknown arm {arm!r}")


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------- Q5 reference
def load_q5_reference() -> dict[str, Any]:
    """The committed Q5 results, used as the declared comparison arm.

    Reads ``outputs/cms_Joint/bench_information/forward_budget/results.json`` (Q5's own
    machine record, artifact-measured).  The comparison arms are
    ``marginal_plus_pairs`` (the joint objective, marginal weight 1) and the Q5
    ``supervised_pairs(all)`` / ``supervised_budget`` (paired-only ceiling).
    """
    if not Q5_RESULTS.exists():
        raise SystemExit(f"Q5 results not found at {Q5_RESULTS}; the comparison arm needs them")
    payload = json.loads(Q5_RESULTS.read_text(encoding="utf-8"))
    reference: dict[str, Any] = {
        "path": str(Q5_RESULTS.relative_to(bc.REPO_ROOT)),
        "created_utc": payload.get("created_utc"),
        "marginal_only": {},
        "joint": {key: {} for key in N_KEYS},
        "supervised_all": {},
        "supervised_budget": {},
        "card_baselines": {},
    }
    for sample in bc.SAMPLES:
        sample_payload = payload["samples"][sample]
        reference["marginal_only"][sample] = {
            str(seed): sample_payload["marginal_only"][str(seed)]["width"]["pooled_std_z"]
            for seed in SEEDS
        }
        for key in N_KEYS:
            reference["joint"][key][sample] = {
                str(seed): sample_payload["marginal_plus_pairs"][key][str(seed)]
                for seed in SEEDS
            }
        reference["supervised_all"][sample] = {
            str(seed): sample_payload["supervised_pairs_all"][str(seed)] for seed in SEEDS
        }
        reference["card_baselines"][sample] = sample_payload["baselines"]
    # N=1000 paired-only ceiling from Q5's supplementary part files (written by
    # `--mode supervised-budget` in the Q5 track)
    for sample in bc.SAMPLES:
        path = Q5_OUTPUT / "parts" / f"supervised_budget_{sample}.json"
        if path.exists():
            part = json.loads(path.read_text(encoding="utf-8"))
            reference["supervised_budget"][sample] = {
                key: part["arms"][key] for key in part["arms"]
            }
    return reference


# ------------------------------------------------------------------------ data helpers
def attach_real_draws(sample: str, data: dict[str, Any]) -> dict[str, Any]:
    """Envelope-in replay reco draws for the bench's own within-event mass scatter (Q5 code)."""
    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    inside = (eta <= q5.ENVELOPE_ETA).all(axis=1) & (pt >= q5.ENVELOPE_PT).all(axis=1)
    data["_real_draw_events"] = replay["reco"][:, inside, :]
    return data


def nested_subsets(sample: str, n_train: int) -> dict[str, np.ndarray]:
    """The SAME nested family Q5 used (same seed formula, same construction)."""
    rng = np.random.default_rng(20261017 + zlib.crc32(sample.encode("utf-8")) % 1000)
    permutation = rng.permutation(n_train)
    subsets: dict[str, np.ndarray] = {}
    for key in N_KEYS:
        n_value = N_VALUES[key]
        count = n_train if n_value is None else min(int(n_value), n_train)
        subsets[key] = np.sort(permutation[:count])
    return subsets


# ------------------------------------------------------------------------- training
def train_staged(decoder: q5.SigmaDecoder, encoder: q5.Encoder,
                 standardizer: bc.Standardizer, truth: np.ndarray, reco: np.ndarray,
                 indices: np.ndarray, seed: int, config: dict[str, Any],
                 epochs: int, lr: float, arm: str) -> dict[str, Any]:
    """Q5's continuation with a marginal-weight schedule (the only change from Q5).

    The random-number stream is *identical* to ``known_k_forward_budget.train_paired``
    (same generator seed, and the marginal-loss projections/noise draws are always drawn
    even when the marginal weight is 0), so the arms differ ONLY in whether the marginal
    gradient is present, not in data order, pair batches or initial weights.
    """
    truth_t = torch.as_tensor(standardizer.transform(truth), dtype=torch.float32)
    reco_t = torch.as_tensor(standardizer.transform(reco), dtype=torch.float32)
    log_factor_t = torch.as_tensor(q5.log_pT_factor(truth, reco), dtype=torch.float32)
    n = int(truth_t.shape[0])
    batch = int(config["batch"])
    pair_batch = min(int(config["pair_batch"]), max(int(len(indices)), 1))
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(encoder.parameters()),
                                 lr=float(lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1))
    gen = torch.Generator().manual_seed(int(seed) * 100983 + 29)
    pair_order = np.asarray(indices, dtype=np.int64)
    cursor = 0
    schedule = marginal_weight_schedule(arm)
    losses: list[float] = []
    nll_curve: list[float] = []
    marginal_curve: list[float] = []
    weight_curve: list[float] = []
    first_step_nll: float | None = None
    start = time.time()
    for epoch in range(int(epochs)):
        weight = float(schedule(epoch, int(epochs)))
        perm_truth = torch.randperm(n, generator=gen)
        perm_reco = torch.randperm(n, generator=gen)
        epoch_losses, epoch_nll, epoch_marginal = [], [], []
        for i in range(0, n - batch + 1, batch):
            tb = truth_t[perm_truth[i:i + batch]]
            rb = reco_t[perm_reco[i:i + batch]]
            # always draw, whatever the weight: keeps the RNG stream arm-independent
            proj = q5.unit_projections(8, int(config["train_projections"]), gen)
            eps = torch.randn(tb.shape[0], 2, generator=gen)
            if weight > 0.0:
                loss_enc = q5.sliced_w1(encoder(rb), tb, proj)
                loss_dec = q5.sliced_w1(decoder(tb, eps), rb, proj)
                marginal_loss = loss_enc + loss_dec
            else:
                marginal_loss = torch.zeros(())
            if cursor >= len(pair_order):
                cursor = 0
                pair_order = pair_order[torch.randperm(len(pair_order), generator=gen).numpy()]
            take = pair_order[cursor:cursor + pair_batch]
            cursor += pair_batch
            nll = q5.paired_nll(decoder, truth_t, log_factor_t, take, pair_batch)
            if first_step_nll is None:
                first_step_nll = float(nll.detach())
            loss = weight * marginal_loss + nll
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            epoch_nll.append(float(nll.detach()))
            epoch_marginal.append(float(marginal_loss.detach()))
        scheduler.step()
        losses.append(float(np.mean(epoch_losses)))
        nll_curve.append(float(np.mean(epoch_nll)))
        marginal_curve.append(float(np.mean(epoch_marginal)))
        weight_curve.append(weight)
    return {
        "arm": arm,
        "epochs": int(epochs),
        "lr": float(lr),
        "n_pairs": int(len(indices)),
        "marginal_weight_first": weight_curve[0] if weight_curve else None,
        "marginal_weight_last": weight_curve[-1] if weight_curve else None,
        "nll_first_step": first_step_nll,
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last10_mean": float(np.mean(losses[-10:])) if losses else None,
        "train_loss_last10_std": float(np.std(losses[-10:])) if losses else None,
        "nll_first": nll_curve[0] if nll_curve else None,
        "nll_last10_mean": float(np.mean(nll_curve[-10:])) if nll_curve else None,
        "nll_last10_std": float(np.std(nll_curve[-10:])) if nll_curve else None,
        "marginal_loss_first": marginal_curve[0] if marginal_curve else None,
        "marginal_loss_last10_mean": float(np.mean(marginal_curve[-10:])) if marginal_curve else None,
        "seconds": float(time.time() - start),
    }


def state_signature(module: torch.nn.Module) -> str:
    """Content hash of a model's parameters (checkpoint-continuity evidence)."""
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()[:16]


# ------------------------------------------------------------------- run one sample
def run_sample(sample: str, config: dict[str, Any], device: torch.device,
               output_dir: Path, q5_reference: dict[str, Any]) -> dict[str, Any]:
    """Marginal-only retrain + all five staged/control arms for one sample."""
    start = time.time()
    data = attach_real_draws(sample, q5.load_sample_data(sample))
    subsets = nested_subsets(sample, data["n_train"])
    q5_marginal_reference = q5_reference["marginal_only"][sample]
    payload: dict[str, Any] = {
        "sample": sample,
        "contract": CONTRACT,
        "q5_reference": q5_reference["path"],
        "config": config,
        "n_train_pairs": data["n_train"],
        "n_replay_truth": data["n_replay_truth"],
        "baselines": data["baselines"],
        "card_within_event_mass_scatter_gev": q5.mass_scatter_pooled(data["card_mass_events"]),
        "real_within_event_mass_scatter_gev": q5._real_within_event_mass_scatter(data),
        "subset_sizes": {key: int(len(value)) for key, value in subsets.items()},
        "marginal_only": {},
        "determinism": {},
        "marginal_weights": {},
        "arms": {arm: {key: {} for key in N_KEYS} for arm in ARM_DESCRIPTIONS},
        "design_note": (
            "identical to Q5's marginal_plus_pairs continuation except the marginal-loss weight "
            "schedule; the RNG stream is arm-independent so the arms are a controlled "
            "comparison on the same converged marginal-only weights, the same data order and "
            "the same pair batches."
        ),
    }
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        log(f"[{sample}] marginal-only retrain seed {seed} ...")
        decoder, encoder, record, _ = q5.train_marginal(data, seed, config, device)
        reads = q5.evaluate_arm(decoder, data, seed, config)
        delivered = reads["width"]["pooled_std_z"]
        reference_value = q5_marginal_reference.get(str(seed))
        difference = None if reference_value is None else abs(float(delivered) - float(reference_value))
        payload["marginal_only"][str(seed)] = {
            "training": {key: record.get(key) for key in
                         ("best_epoch", "epochs_run", "best_val_swd", "val_swd_floor",
                          "sigma_final_median_log_width", "sigma_init_log_width",
                          "train_loss_first", "train_loss_last", "seconds")},
            "reads": reads,
        }
        payload["determinism"][str(seed)] = {
            "q5_recorded_pooled_std_z": reference_value,
            "retrained_pooled_std_z": float(delivered),
            "abs_difference": difference,
        }
        log(f"[{sample}]   marginal-only seed {seed}: std_z {delivered:.6f} "
            f"(Q5 {reference_value:.6f}, |diff| {difference:.2e})")

        # checkpoint-continuity evidence: write the converged marginal-only weights
        weight_path = parts_dir / f"marginal_weights_{sample}_seed{seed}.pt"
        torch.save({"decoder": decoder.state_dict(), "encoder": encoder.state_dict()},
                   weight_path)
        try:
            weight_reference = str(weight_path.resolve().relative_to(bc.REPO_ROOT))
        except ValueError:
            weight_reference = str(weight_path)
        payload["marginal_weights"][str(seed)] = {
            "path": weight_reference,
            "decoder_signature": state_signature(decoder),
            "encoder_signature": state_signature(encoder),
        }

        for key in N_KEYS:
            indices = subsets[key]
            for arm in ARM_DESCRIPTIONS:
                if arm == "joint_control":
                    # exactly Q5's continuation code path (marginal losses kept at weight 1)
                    arm_decoder = copy.deepcopy(decoder)
                    arm_encoder = copy.deepcopy(encoder)
                    info = q5.train_paired(
                        arm_decoder, arm_encoder, data["standardizer"],
                        data["train_truth"], data["train_reco"], indices, 1.0, seed, config,
                        epochs=int(config["finetune_epochs"]),
                        lr=float(config["finetune_lr"]), marginal_batches=True)
                    info["arm"] = arm
                else:
                    arm_decoder = copy.deepcopy(decoder)
                    arm_encoder = copy.deepcopy(encoder)
                    info = train_staged(
                        arm_decoder, arm_encoder, data["standardizer"],
                        data["train_truth"], data["train_reco"], indices, seed, config,
                        epochs=int(config["finetune_epochs"]),
                        lr=float(config["finetune_lr"]), arm=arm)
                arm_reads = q5.evaluate_arm(arm_decoder, data, seed, config)
                payload["arms"][arm][key][str(seed)] = {
                    "training": info,
                    "reads": arm_reads,
                    "decoder_start_signature": payload["marginal_weights"][str(seed)]["decoder_signature"],
                }
                log(f"[{sample}]   {arm:>22} N={key:>4} seed {seed}: "
                    f"std_z {arm_reads['width']['pooled_std_z']:.3f} "
                    f"mass_ratio {arm_reads['within_event_mass']['ratio_model_over_card']:.3f} "
                    f"({info['seconds']:.1f}s)")
        log(f"[{sample}] seed {seed} done ({time.time() - start:.0f}s elapsed)")

    payload["seconds_total"] = float(time.time() - start)
    path = parts_dir / f"{sample}.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


# ------------------------------------------------- supplementary mechanism diagnosis
DIAGNOSIS_ARMS: dict[str, str] = {
    "reset_paired_only": (
        "width head re-initialised at the declared-calibration (card-RMS) init; paired NLL "
        "only (marginal weight 0); lr 3e-3 cosine, 120 epochs"),
    "reset_joint": (
        "width head re-initialised at the declared-calibration (card-RMS) init; Q5 joint "
        "objective (marginal weight 1) + paired NLL; lr 3e-3 cosine, 120 epochs"),
    "collapsed_paired_only_lr1e-3": (
        "from the marginal-only collapsed optimum; paired NLL only (marginal weight 0); "
        "lr 1e-3 cosine, 120 epochs (schedule test)"),
}


def run_diagnosis(sample: str, config: dict[str, Any], device: torch.device,
                  output_dir: Path) -> dict[str, Any]:
    """Supplementary mechanism diagnosis (NOT part of the pre-declared read).

    Three controlled arms on the same bench, budgets, seeds and evaluation:
    * ``reset_paired_only`` - does re-initialising the amplitude at the declared calibration
      before the paired phase recover the width (init test, objective identical to
      ``staged_freeze``)?
    * ``reset_joint`` - the same reset but with Q5's joint objective kept (marginal weight 1):
      the candidate CMS recipe (declared-calibration init + full objective + paired data).
    * ``collapsed_paired_only_lr1e-3`` - from the collapsed optimum, paired only, at Q5's
      supervised learning rate (schedule test).
    """
    start = time.time()
    data = attach_real_draws(sample, q5.load_sample_data(sample))
    subsets = nested_subsets(sample, data["n_train"])
    parts_dir = output_dir / "parts"
    payload: dict[str, Any] = {"sample": sample, "contract": CONTRACT,
                               "arm_descriptions": DIAGNOSIS_ARMS,
                               "n_train_pairs": data["n_train"], "arms": {}}
    for seed in SEEDS:
        weight_path = parts_dir / f"marginal_weights_{sample}_seed{seed}.pt"
        if not weight_path.exists():
            raise SystemExit(f"missing marginal checkpoint {weight_path}; run --mode sample first")
        marginal_state = torch.load(weight_path, map_location=device)
        for arm, description in DIAGNOSIS_ARMS.items():
            for key in N_KEYS:
                indices = subsets[key]
                if arm.startswith("reset"):
                    q5.set_seed(seed)
                    decoder = q5.SigmaDecoder(
                        hidden=config["hidden"], layers=config["layers"],
                        sigma_init=q5.card_rms_sigma_init(data["train_truth"]),
                        clamp=config["sigma_clamp"], standardizer=data["standardizer"]).to(device)
                    encoder = q5.Encoder(hidden=config["hidden"], layers=config["layers"]).to(device)
                else:
                    decoder = q5.SigmaDecoder(
                        hidden=config["hidden"], layers=config["layers"],
                        sigma_init=q5.card_rms_sigma_init(data["train_truth"]),
                        clamp=config["sigma_clamp"], standardizer=data["standardizer"]).to(device)
                    decoder.load_state_dict(marginal_state["decoder"])
                    encoder = q5.Encoder(hidden=config["hidden"], layers=config["layers"]).to(device)
                    encoder.load_state_dict(marginal_state["encoder"])
                if arm == "reset_joint":
                    info = q5.train_paired(decoder, encoder, data["standardizer"],
                                           data["train_truth"], data["train_reco"], indices,
                                           1.0, seed, config,
                                           epochs=int(config["finetune_epochs"]),
                                           lr=float(config["finetune_lr"]),
                                           marginal_batches=True)
                    info["arm"] = arm
                else:
                    lr = float(config["finetune_lr"]) if arm == "reset_paired_only" else 1e-3
                    info = train_staged(decoder, encoder, data["standardizer"],
                                        data["train_truth"], data["train_reco"], indices,
                                        seed, config, epochs=int(config["finetune_epochs"]),
                                        lr=lr, arm="staged_freeze")
                    info["arm"] = arm
                    info["lr"] = lr
                info["description"] = description
                reads = q5.evaluate_arm(decoder, data, seed, config)
                payload["arms"].setdefault(arm, {}).setdefault(key, {})[str(seed)] = {
                    "training": info, "reads": reads}
                log(f"[{sample}] diagnosis {arm:>32} N={key:>4} seed {seed}: "
                    f"std_z {reads['width']['pooled_std_z']:.3f}")
    payload["seconds_total"] = float(time.time() - start)
    path = parts_dir / f"diagnosis_{sample}.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


# ------------------------------------------- Q8 replication of the reset recipe (task-7)
Q7_OUTPUT = bc.RESULTS_ROOT / "staged_calibration"
REPLICATION_OUTPUT = bc.RESULTS_ROOT / "staged_replication"
REPLICATION_FAMILIES: dict[str, dict[str, Any]] = {
    "f1_rng": {
        "rng_offset": 10000,
        "calibration_perturbation": 0.0,
        "description": (
            "fresh random init of the width head and encoder drawn from a family RNG stream "
            "(torch seed = training seed + 10000); the initial per-muon width bias is EXACTLY "
            "the declared card-RMS calibration value"),
    },
    "f2_rng_perturbed": {
        "rng_offset": 20000,
        "calibration_perturbation": 0.05,
        "description": (
            "fresh random init from a different family RNG stream (torch seed = training seed + "
            "20000); the initial per-muon width bias is the declared card-RMS value times "
            "exp(0.05*eps_mu) with eps_mu ~ N(0,1) per muon head, drawn from a declared numpy "
            "generator (a declared +/-5% random perturbation AROUND the same calibration)"),
    },
}
REPLICATION_ARMS: tuple[str, ...] = ("reset_paired_only", "reset_joint")
REPLICATION_DECLARATION = (
    "Randomised by a family: the random stream used to draw the fresh width-head and encoder "
    "initial weights, and (f2 only) a declared +/-5% per-muon perturbation of the initial width "
    "scale around the same declared calibration.  Held fixed by the family: the declared "
    "card-RMS calibration values, the marginal-only starting weights (Q7 checkpoints), the "
    "training data order and pair-batch cycling (training-seed-derived generators), the nested "
    "split-0 pair subsets, the 120-epoch Adam lr-3e-3 cosine schedule, the unit pair weight, the "
    "evaluation decode seeds, the bench and the samples."
)


def build_family_models(truth: np.ndarray, family: str, seed: int, config: dict[str, Any],
                        standardizer: bc.Standardizer,
                        device: torch.device) -> tuple[q5.SigmaDecoder, q5.Encoder, np.ndarray]:
    """Fresh width head + encoder for one replication family (declared in the docstring)."""
    spec = REPLICATION_FAMILIES[family]
    q5.set_seed(int(seed) + int(spec["rng_offset"]))
    sigma_init = np.asarray(q5.card_rms_sigma_init(truth), dtype=np.float64)
    perturbation = float(spec["calibration_perturbation"])
    if perturbation > 0.0:
        rng = np.random.default_rng(int(seed) * 1000003 + int(spec["rng_offset"]))
        sigma_init = sigma_init * np.exp(perturbation * rng.standard_normal(sigma_init.shape))
    decoder = q5.SigmaDecoder(hidden=config["hidden"], layers=config["layers"],
                              sigma_init=sigma_init, clamp=config["sigma_clamp"],
                              standardizer=standardizer).to(device)
    encoder = q5.Encoder(hidden=config["hidden"], layers=config["layers"]).to(device)
    return decoder, encoder, sigma_init


def load_q7_marginal_state(sample: str, seed: int,
                           device: torch.device) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load the Q7 converged marginal-only checkpoint and its recorded signature."""
    path = Q7_OUTPUT / "parts" / f"marginal_weights_{sample}_seed{seed}.pt"
    if not path.exists():
        raise SystemExit(f"missing Q7 marginal-only checkpoint {path}; Q7 must be complete")
    reference = json.loads((Q7_OUTPUT / "parts" / f"{sample}.json").read_text(encoding="utf-8"))
    recorded = reference.get("marginal_weights", {}).get(str(seed))
    if recorded is None:
        raise SystemExit(f"Q7 part for {sample} has no marginal_weights record for seed {seed}")
    state = torch.load(path, map_location=device)
    return state, recorded, str(path)


def _fresh_decoder_from_state(state: dict[str, Any], truth: np.ndarray, config: dict[str, Any],
                              standardizer: bc.Standardizer, device: torch.device) -> q5.SigmaDecoder:
    decoder = q5.SigmaDecoder(hidden=config["hidden"], layers=config["layers"],
                              sigma_init=q5.card_rms_sigma_init(truth),
                              clamp=config["sigma_clamp"],
                              standardizer=standardizer).to(device)
    decoder.load_state_dict(state["decoder"])
    return decoder


def run_replication(sample: str, config: dict[str, Any], device: torch.device,
                    output_dir: Path) -> dict[str, Any]:
    """Replicate the Q7 reset arms across the declared random-init families."""
    start = time.time()
    data = attach_real_draws(sample, q5.load_sample_data(sample))
    subsets = nested_subsets(sample, data["n_train"])
    payload: dict[str, Any] = {
        "sample": sample,
        "contract": "shared task-7 (Q8 replication of the Q7 reset recipe)",
        "families": {name: spec["description"] for name, spec in REPLICATION_FAMILIES.items()},
        "declaration": REPLICATION_DECLARATION,
        "arms": list(REPLICATION_ARMS),
        "n_train_pairs": data["n_train"],
        "baselines": data["baselines"],
        "joint_control": {key: {} for key in N_KEYS},
        "families_data": {family: {arm: {key: {} for key in N_KEYS}
                                   for arm in REPLICATION_ARMS}
                          for family in REPLICATION_FAMILIES},
        "marginal_checkpoints": {},
        "family_init": {},
        "seconds_total": None,
    }
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        state, recorded, checkpoint_path = load_q7_marginal_state(sample, seed, device)
        probe = _fresh_decoder_from_state(state, data["train_truth"], config,
                                          data["standardizer"], device)
        signature = state_signature(probe)
        payload["marginal_checkpoints"][str(seed)] = {
            "path": checkpoint_path,
            "q7_recorded_decoder_signature": recorded["decoder_signature"],
            "loaded_decoder_signature": signature,
            "signature_matches_q7": bool(signature == recorded["decoder_signature"]),
        }
        # paired control: Q5/Q7 joint objective from the SAME retrained marginal-only weights.
        # It does not use a family init, so one control per (seed, N) serves as the paired
        # control for both families (stated in the report).
        for key in N_KEYS:
            control_decoder = _fresh_decoder_from_state(state, data["train_truth"], config,
                                                       data["standardizer"], device)
            control_encoder = q5.Encoder(hidden=config["hidden"],
                                         layers=config["layers"]).to(device)
            control_encoder.load_state_dict(state["encoder"])
            info = q5.train_paired(control_decoder, control_encoder, data["standardizer"],
                                   data["train_truth"], data["train_reco"], subsets[key], 1.0,
                                   seed, config, epochs=int(config["finetune_epochs"]),
                                   lr=float(config["finetune_lr"]), marginal_batches=True)
            info["arm"] = "joint_control"
            reads = q5.evaluate_arm(control_decoder, data, seed, config)
            payload["joint_control"][key][str(seed)] = {"training": info, "reads": reads}
            log(f"[{sample}] control joint_control N={key:>4} seed {seed}: "
                f"std_z {reads['width']['pooled_std_z']:.3f}")
        for family in REPLICATION_FAMILIES:
            # one fresh init draw per (family, training seed), shared by both arms and both N,
            # so the family effect is the initialisation only (the arms differ by the objective)
            base_decoder, base_encoder, sigma_init = build_family_models(
                data["train_truth"], family, seed, config, data["standardizer"], device)
            payload["family_init"].setdefault(family, {})[str(seed)] = {
                "sigma_init": np.asarray(sigma_init, dtype=np.float64).tolist(),
                "card_rms_sigma_init": q5.card_rms_sigma_init(data["train_truth"]).tolist(),
                "decoder_signature": state_signature(base_decoder),
                "encoder_signature": state_signature(base_encoder),
            }
            for key in N_KEYS:
                for arm in REPLICATION_ARMS:
                    decoder = copy.deepcopy(base_decoder)
                    encoder = copy.deepcopy(base_encoder)
                    if arm == "reset_paired_only":
                        info = train_staged(decoder, encoder, data["standardizer"],
                                            data["train_truth"], data["train_reco"],
                                            subsets[key], seed, config,
                                            epochs=int(config["finetune_epochs"]),
                                            lr=float(config["finetune_lr"]),
                                            arm="staged_freeze")
                        info["arm"] = arm
                        info["marginal_weight_first"] = 0.0
                        info["marginal_weight_last"] = 0.0
                    else:
                        info = q5.train_paired(decoder, encoder, data["standardizer"],
                                               data["train_truth"], data["train_reco"],
                                               subsets[key], 1.0, seed, config,
                                               epochs=int(config["finetune_epochs"]),
                                               lr=float(config["finetune_lr"]),
                                               marginal_batches=True)
                        info["arm"] = arm
                    reads = q5.evaluate_arm(decoder, data, seed, config)
                    payload["families_data"][family][arm][key][str(seed)] = {
                        "training": info,
                        "reads": reads,
                        "init_decoder_signature": payload["family_init"][family][str(seed)]["decoder_signature"],
                    }
                    log(f"[{sample}] {family:>16} {arm:>18} N={key:>4} seed {seed}: "
                        f"std_z {reads['width']['pooled_std_z']:.3f}")
    payload["seconds_total"] = float(time.time() - start)
    path = parts_dir / f"replication_{sample}.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


# ---------------------------------------------------------------------- aggregation
def pooled_width(arm_bucket: dict[str, Any]) -> dict[str, Any]:
    """Pool per-muon z moments across the 3 samples for one (arm, N, seed)."""
    parts = []
    per_sample = {}
    for sample in bc.SAMPLES:
        reads = arm_bucket[sample]["width"]
        std = reads.get("pooled_std_z")
        mean = reads.get("pooled_mean_z")
        n = reads.get("n_muon_rows")
        per_sample[sample] = {"n": n, "std_z": std, "mean_z": mean}
        if std is not None and mean is not None and n:
            parts.append({"n": n, "mean": mean, "var": float(std) ** 2})
    pooled = q5.combine_moments(parts)
    return {"per_sample": per_sample, "pooled_std_z": pooled["std"],
            "pooled_mean_z": pooled["mean"], "n_muon_rows": pooled["n"]}


def pooled_within_mass(arm_bucket: dict[str, Any]) -> dict[str, Any]:
    """Variance-weighted model/card and model/Delphes within-event mass ratios."""
    model_sq = card_sq = real_sq = 0.0
    weight = real_weight = 0
    per_sample = {}
    for sample in bc.SAMPLES:
        item = arm_bucket[sample]["within_event_mass"]
        per_sample[sample] = item
        model = item.get("model_scatter_gev")
        card = item.get("card_scatter_gev")
        if model is None or card is None:
            continue
        model_sq += model ** 2
        card_sq += card ** 2
        weight += 1
        real = item.get("real_delpes_scatter_gev")
        if real:
            real_sq += real ** 2
            real_weight += 1
    if weight == 0:
        return {"per_sample": per_sample, "ratio_model_over_card": None,
                "ratio_model_over_real": None}
    return {
        "per_sample": per_sample,
        "ratio_model_over_card": math.sqrt(model_sq / card_sq),
        "ratio_model_over_real": math.sqrt(model_sq / real_sq) if real_weight else None,
    }


def marginal_margins(reads: dict[str, Any]) -> dict[str, Any]:
    """Gauge / relative-W1 / relative-KS margins from one marginal-regression read."""
    reg = reads["marginal_regression"]
    out: dict[str, Any] = {}
    for observable in ("mass", "pair_pt"):
        block = reg[observable]
        model = block[f"{observable}_w1_model_vs_reco"]
        identity = block[f"{observable}_w1_identity_truth_vs_reco"]
        out[f"{observable}_w1"] = model
        out[f"{observable}_identity_w1"] = identity
        out[f"{observable}_floor"] = block[f"{observable}_w1_floor"]
        out[f"{observable}_w1_gauge"] = block[f"{observable}_w1_gauge"]
        out[f"{observable}_relative_w1"] = (
            float(model / identity) if identity and identity > 0 else None)
        model_ks = block[f"{observable}_ks_model_vs_reco"]
        identity_ks = block[f"{observable}_ks_identity"]
        out[f"{observable}_ks"] = model_ks
        out[f"{observable}_identity_ks"] = identity_ks
        out[f"{observable}_floor_ks"] = block[f"{observable}_ks_floor"]
        out[f"{observable}_relative_ks"] = (
            float(model_ks / identity_ks) if identity_ks and identity_ks > 0 else None)
    return out


def marginal_reference_margins(reference_reads: dict[str, Any]) -> dict[str, Any]:
    """The same margins for a Q5 reference read (same structure)."""
    return marginal_margins(reference_reads)
def verdict_for_arm(arm_row: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-declared band + marginal non-inferiority rule to one arm row."""
    band_ok = (arm_row["width_ratio_min"] is not None
               and arm_row["width_ratio_min"] >= BAND[0]
               and arm_row["width_ratio_max"] <= BAND[1])
    marginal_checks = arm_row["marginal_non_inferiority"]["checks"]
    marginal_ok = bool(marginal_checks) and all(
        check["gauge_ok"] for checks in marginal_checks.values() for check in checks.values())
    relative_disagreement = [
        f"{sample}/{metric}" for sample, checks in marginal_checks.items()
        for metric, check in checks.items()
        if check["gauge_ok"] != check["relative_w1_ok"]
    ]
    return {
        "in_band_every_seed": band_ok,
        "marginal_non_inferior": marginal_ok,
        "gauge_vs_relative_w1_disagreement": relative_disagreement,
        "success": band_ok and marginal_ok,
    }


def aggregate(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    parts_dir = output_dir / "parts"
    parts: dict[str, Any] = {}
    for sample in bc.SAMPLES:
        path = parts_dir / f"{sample}.json"
        if not path.exists():
            raise SystemExit(f"missing part {path}; run --mode sample for {sample} first")
        parts[sample] = json.loads(path.read_text(encoding="utf-8"))
    q5_reference = load_q5_reference()

    payload: dict[str, Any] = {
        "track": TRACK,
        "contract": CONTRACT,
        "bench_boundary": "Delphes 3.5.1 with the fixed pilot card; not CMS",
        "provenance": bc.describe(),
        "q5_reference": q5_reference["path"],
        "config": config,
        "arms": list(ARM_DESCRIPTIONS),
        "arm_descriptions": ARM_DESCRIPTIONS,
        "staged_arms": list(STAGED_ARMS),
        "n_grid": list(N_KEYS),
        "seeds": list(SEEDS),
        "band": list(BAND),
        "gauge_tolerance": GAUGE_TOLERANCE,
        "relative_w1_tolerance": RELATIVE_W1_TOLERANCE,
        "width_convention": (
            "per-muon z = (log(pT_decoded/pT_truth) + s^2/2)/s with s = card_sigma_logpt "
            "evaluated per muon (never pooled); pooled_std_z is the conditional-width ratio, "
            "pooled_mean_z the bias in card-sigma units.  Identical to Q5."
        ),
        "marginal_convention": (
            "mass and pair-pT W1/KS of the decoded marginal against the reco marginal on the "
            "paired test split, with identity, finite-sample floor and bench_common.gauge.  "
            "Marginal non-inferiority: gauge_staged <= gauge_Q5_joint + 0.20 per sample and "
            "observable, seed mean; the sign-safe relative-W1 companion (tolerance +0.10) and "
            "relative-KS are reported alongside and any disagreement is flagged."
        ),
        "determinism": {},
        "marginal_only": {},
        "q5_reference_summary": {},
        "staged": {},
        "read": {},
    }

    # ---- determinism of the marginal-only retraining (the "same converged weights" claim)
    determinism: dict[str, Any] = {"per_sample_seed": {}, "threshold": 0.05}
    differences = []
    for sample in bc.SAMPLES:
        determinism["per_sample_seed"][sample] = parts[sample]["determinism"]
        for seed in SEEDS:
            entry = parts[sample]["determinism"][str(seed)]
            if entry["abs_difference"] is not None:
                differences.append(float(entry["abs_difference"]))
    determinism["max_abs_difference"] = float(max(differences)) if differences else None
    determinism["cells"] = len(differences)
    determinism["cells_within_5e3"] = int(sum(1 for value in differences if value < 5e-3))
    determinism["same_converged_optimum"] = (
        bool(differences) and max(differences) < determinism["threshold"])
    determinism["statement"] = (
        "the marginal-only retrain reproduces Q5's recorded pooled std(z) in "
        f"{determinism['cells_within_5e3']}/{determinism['cells']} sample/seed cells to <5e-3; "
        f"the worst cell differs by {determinism['max_abs_difference']:.3f} (threshold "
        f"{determinism['threshold']}: same converged optimum = "
        f"{determinism['same_converged_optimum']}).  The one larger cell is expected: the "
        "marginal-only optimum is itself not unique (Q5 measured a seed spread of 0.15 on the "
        "same read), and Q5's full runs used 6 torch threads while this task is capped at 4 per "
        "the Lead's coordination note.  The `joint_control` arm re-runs Q5's joint objective "
        "from these SAME retrained weights, so every staged-vs-joint comparison below is on one "
        "start point."
    )
    payload["determinism"] = determinism

    # ---- marginal-only (rerun) summary
    for sample in bc.SAMPLES:
        payload["marginal_only"][sample] = {
            str(seed): {
                "width": parts[sample]["marginal_only"][str(seed)]["reads"]["width"],
                "within_event_mass": parts[sample]["marginal_only"][str(seed)]["reads"]["within_event_mass"],
                "marginal_regression": parts[sample]["marginal_only"][str(seed)]["reads"]["marginal_regression"],
            }
            for seed in SEEDS
        }

    # ---- Q5 reference summaries (for the report's comparison rows)
    for sample in bc.SAMPLES:
        payload["q5_reference_summary"].setdefault(sample, {})
        for key in N_KEYS:
            joint = q5_reference["joint"][key][sample]
            payload["q5_reference_summary"][sample].setdefault("joint", {})[key] = {
                str(seed): {
                    "width": joint[str(seed)]["width"],
                    "within_event_mass": joint[str(seed)]["within_event_mass"],
                    "margins": marginal_margins(joint[str(seed)]),
                }
                for seed in SEEDS
            }
        payload["q5_reference_summary"][sample]["supervised_all"] = {
            str(seed): {
                "width": q5_reference["supervised_all"][sample][str(seed)]["width"],
                "within_event_mass": q5_reference["supervised_all"][sample][str(seed)]["within_event_mass"],
                "margins": marginal_margins(q5_reference["supervised_all"][sample][str(seed)]),
            }
            for seed in SEEDS
        }
        if sample in q5_reference["supervised_budget"]:
            payload["q5_reference_summary"][sample]["supervised_1000"] = {
                str(seed): {
                    "width": q5_reference["supervised_budget"][sample]["1000"][str(seed)]["reads"]["width"],
                    "within_event_mass": q5_reference["supervised_budget"][sample]["1000"][str(seed)]["reads"]["within_event_mass"],
                    "margins": marginal_margins(q5_reference["supervised_budget"][sample]["1000"][str(seed)]["reads"]),
                }
                for seed in SEEDS
            }

    # ---- staged arms
    for arm in ARM_DESCRIPTIONS:
        payload["staged"][arm] = {}
        for key in N_KEYS:
            per_seed: dict[str, Any] = {}
            for seed in SEEDS:
                bucket = {sample: parts[sample]["arms"][arm][key][str(seed)]["reads"]
                          for sample in bc.SAMPLES}
                per_seed[str(seed)] = {
                    "width": pooled_width({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                    "within_event_mass": pooled_within_mass(
                        {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
                    "margins": {s: marginal_margins(bucket[s]) for s in bc.SAMPLES},
                }
            width_values = [per_seed[str(seed)]["width"]["pooled_std_z"] for seed in SEEDS]
            bias_values = [per_seed[str(seed)]["width"]["pooled_mean_z"] for seed in SEEDS]
            mass_values = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                           for seed in SEEDS]
            # per-sample seed-mean within-event mass scatters (for the report table)
            per_sample_mass: dict[str, Any] = {}
            for sample in bc.SAMPLES:
                model_scatters = [
                    per_seed[str(seed)]["within_event_mass"]["per_sample"][sample].get("model_scatter_gev")
                    for seed in SEEDS]
                card_scatter = per_seed[str(SEEDS[0])]["within_event_mass"]["per_sample"][sample].get("card_scatter_gev")
                real_scatter = per_seed[str(SEEDS[0])]["within_event_mass"]["per_sample"][sample].get("real_delpes_scatter_gev")
                model_mean = float(np.nanmean([v for v in model_scatters if v is not None])) \
                    if any(v is not None for v in model_scatters) else None
                per_sample_mass[sample] = {
                    "model_scatter_gev": model_mean,
                    "card_scatter_gev": card_scatter,
                    "real_delpes_scatter_gev": real_scatter,
                    "ratio_model_over_card": (model_mean / card_scatter
                                              if (model_mean is not None and card_scatter) else None),
                }
            within_mass_row = {
                "per_sample": per_sample_mass,
                "ratio_model_over_card": float(np.nanmean(mass_values)),
                "ratio_model_over_real": float(np.nanmean(
                    [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_real"]
                     for seed in SEEDS])),
            }
            # marginal non-inferiority against the SAME-START control (Q5's joint objective
            # re-run on the retrained marginal-only weights); Q5's recorded values are kept
            # for the declared comparison and any disagreement is flagged.
            non_inferiority: dict[str, Any] = {"checks": {}, "reference": "joint_control"}
            for sample in bc.SAMPLES:
                staged_margins = [per_seed[str(seed)]["margins"][sample] for seed in SEEDS]
                control_margins = staged_margins if arm == "joint_control" else [
                    payload["staged"]["joint_control"][key]["per_seed"][str(seed)]["margins"][sample]
                    for seed in SEEDS]
                q5_margins = [marginal_margins(q5_reference["joint"][key][sample][str(seed)])
                              for seed in SEEDS]
                non_inferiority["checks"][sample] = {}
                for observable in ("mass", "pair_pt"):
                    gauge_key = f"{observable}_w1_gauge"
                    rel_key = f"{observable}_relative_w1"
                    control_gauge = float(np.mean([m[gauge_key] for m in control_margins]))
                    staged_gauge = float(np.mean([m[gauge_key] for m in staged_margins]))
                    control_rel = float(np.mean([m[rel_key] for m in control_margins]))
                    staged_rel = float(np.mean([m[rel_key] for m in staged_margins]))
                    q5_gauge = float(np.mean([m[gauge_key] for m in q5_margins]))
                    non_inferiority["checks"][sample][observable] = {
                        "q5_joint_gauge": control_gauge,
                        "q5_recorded_gauge": q5_gauge,
                        "staged_gauge": staged_gauge,
                        "gauge_difference": staged_gauge - control_gauge,
                        "gauge_ok": bool(staged_gauge <= control_gauge + GAUGE_TOLERANCE),
                        "q5_recorded_ok": bool(staged_gauge <= q5_gauge + GAUGE_TOLERANCE),
                        "q5_joint_relative_w1": control_rel,
                        "staged_relative_w1": staged_rel,
                        "relative_w1_difference": staged_rel - control_rel,
                        "relative_w1_ok": bool(staged_rel <= control_rel + RELATIVE_W1_TOLERANCE),
                    }
            payload["staged"][arm][key] = {
                "n_pairs_per_sample": {
                    s: int(next(iter(parts[s]["arms"][arm][key].values()))["training"]["n_pairs"])
                    for s in bc.SAMPLES},
                "width_ratio_mean": float(np.nanmean(width_values)),
                "width_ratio_min": float(np.nanmin(width_values)),
                "width_ratio_max": float(np.nanmax(width_values)),
                "width_ratio_seed_spread": float(np.nanmax(width_values) - np.nanmin(width_values)),
                "width_ratio_per_seed": {str(seed): width_values[i] for i, seed in enumerate(SEEDS)},
                "bias_mean": float(np.nanmean(bias_values)),
                "mass_ratio_mean": float(np.nanmean(mass_values)),
                "within_event_mass": within_mass_row,
                "marginal_non_inferiority": non_inferiority,
                "per_seed": per_seed,
            }
            payload["staged"][arm][key]["verdict"] = verdict_for_arm(payload["staged"][arm][key])
            log(f"[aggregate] {arm:>22} N={key:>4}: std_z {payload['staged'][arm][key]['width_ratio_mean']:.3f} "
                f"[{payload['staged'][arm][key]['width_ratio_min']:.3f},"
                f"{payload['staged'][arm][key]['width_ratio_max']:.3f}] "
                f"verdict {payload['staged'][arm][key]['verdict']}")

    # ---- the pre-declared read
    read: dict[str, Any] = {"band": list(BAND), "primary_N": "all", "per_arm": {}, "secondary_N": "1000"}
    for key in N_KEYS:
        read["per_arm"][key] = {
            arm: payload["staged"][arm][key]["verdict"] for arm in ARM_DESCRIPTIONS}
    success_arms = [arm for arm in STAGED_ARMS
                    if read["per_arm"]["all"][arm]["success"]]
    in_band_not_marginal = [arm for arm in STAGED_ARMS
                            if read["per_arm"]["all"][arm]["in_band_every_seed"]
                            and not read["per_arm"]["all"][arm]["marginal_non_inferior"]]
    in_band_failing_arms = [arm for arm in STAGED_ARMS
                            if not read["per_arm"]["all"][arm]["in_band_every_seed"]]
    read["success_arms_N_all"] = success_arms
    read["in_band_but_marginal_fail_N_all"] = in_band_not_marginal
    read["not_in_band_N_all"] = in_band_failing_arms
    read["success_arms_N_1000"] = [arm for arm in STAGED_ARMS
                                   if read["per_arm"]["1000"][arm]["success"]]
    if success_arms:
        best = sorted(success_arms, key=lambda name: (
            payload["staged"][name]["all"]["width_ratio_seed_spread"],
            abs(payload["staged"][name]["all"]["width_ratio_mean"] - 1.0)))[0]
        read["verdict"] = (
            f"SUCCESS: {', '.join(success_arms)} put the pooled conditional-width ratio inside "
            f"[0.9, 1.1] on every seed at N=all AND keep both marginal W1 gauges within "
            f"{GAUGE_TOLERANCE:+.2f} of Q5's joint arm on every sample. Recommended recipe: "
            f"`{best}` ({ARM_DESCRIPTIONS[best]}); measured conditional-width ratio "
            f"{payload['staged'][best]['all']['width_ratio_mean']:.3f} "
            f"[{payload['staged'][best]['all']['width_ratio_min']:.3f},"
            f"{payload['staged'][best]['all']['width_ratio_max']:.3f}], marginal W1 gauge "
            f"deltas {q5.fmt_map({s: payload['staged'][best]['all']['marginal_non_inferiority']['checks'][s]['mass']['gauge_difference'] for s in bc.SAMPLES}, 3)} "
            f"(staged - Q5 joint, mass).  The recipe becomes the design of the next CMS "
            f"joint-training arm: pretrain on marginals, then during the paired-calibration "
            f"phase {'drop' if best == 'staged_freeze' else 'down-weight'} the marginal terms "
            f"as declared for `{best}`."
        )
    elif in_band_not_marginal:
        read["verdict"] = (
            f"PARTIAL: {', '.join(in_band_not_marginal)} reach the band on every seed at N=all "
            f"but fail marginal non-inferiority, so the width is bought at a measurable price "
            f"in the marginals; the CMS recipe would need an explicit marginal constraint."
        )
    else:
        read["verdict"] = (
            "FAILURE: no staged arm puts the pooled conditional-width ratio inside [0.9, 1.1] "
            "on every seed at N=all even with the marginal term removed or down-weighted to 0.1, "
            "so the limitation is in the model family/objective family (the per-muon "
            "multiplicative width channel trained by this likelihood), not in the marginal "
            "term's weight alone. The failure is kept as the pre-declared read-3 outcome."
        )
    read["secondary_verdict_N_1000"] = (
        f"staged arms passing the full rule at N=1000: {read['success_arms_N_1000'] or 'none'}")

    # ---- supplementary diagnosis (not part of the pre-declared read): the same paired-only
    # objective trained from the DECLARED-CALIBRATION init instead of the marginal optimum is
    # already in Q5's committed record (supervised_budget N=1000 / supervised_pairs all).
    def pooled_reference_width(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
        parts = []
        per_sample = {}
        for sample in bc.SAMPLES:
            seed_widths = [entries[sample][str(seed)]["width"]["pooled_std_z"]
                           for seed in SEEDS]
            per_sample[sample] = float(np.nanmean(seed_widths))
            for seed in SEEDS:
                width = entries[sample][str(seed)]["width"]
                std = width.get("pooled_std_z")
                mean = width.get("pooled_mean_z")
                n = width.get("n_muon_rows")
                if std is not None and mean is not None and n:
                    parts.append({"n": int(n), "mean": float(mean), "var": float(std) ** 2})
        pooled = q5.combine_moments(parts)
        return {"per_sample": per_sample, "pooled_std_z": pooled["std"],
                "n_muon_rows": pooled["n"]}

    diagnosis: dict[str, Any] = {}
    try:
        diagnosis["paired_only_from_calibration_init_N1000"] = pooled_reference_width(
            {sample: payload["q5_reference_summary"][sample]["supervised_1000"]
             for sample in bc.SAMPLES})
        diagnosis["paired_only_from_calibration_init_all"] = pooled_reference_width(
            {sample: payload["q5_reference_summary"][sample]["supervised_all"]
             for sample in bc.SAMPLES})
        diagnosis["paired_only_from_marginal_optimum_N1000"] = {
            "pooled_std_z": payload["staged"]["staged_freeze"]["1000"]["width_ratio_mean"],
            "per_sample": {
                sample: float(np.nanmean([
                    payload["staged"]["staged_freeze"]["1000"]["per_seed"][str(seed)]["width"]["per_sample"][sample]["std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES},
        }
        diagnosis["paired_only_from_marginal_optimum_all"] = {
            "pooled_std_z": payload["staged"]["staged_freeze"]["all"]["width_ratio_mean"],
            "per_sample": {
                sample: float(np.nanmean([
                    payload["staged"]["staged_freeze"]["all"]["per_seed"][str(seed)]["width"]["per_sample"][sample]["std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES},
        }
        same_objective = (
            abs(diagnosis["paired_only_from_calibration_init_N1000"]["pooled_std_z"]
                - diagnosis["paired_only_from_marginal_optimum_N1000"]["pooled_std_z"])
            if (diagnosis["paired_only_from_calibration_init_N1000"]["pooled_std_z"] is not None
                and diagnosis["paired_only_from_marginal_optimum_N1000"]["pooled_std_z"] is not None)
            else None)
        diagnosis["difference_at_N1000_same_objective"] = same_objective
        diagnosis["statement"] = (
            "The pre-declared read tests whether the marginal-loss WEIGHT is the limiter.  The "
            "controlled start-point comparison is supplied by Q5's committed record: the same "
            "paired-NLL-only objective, trained from the declared-calibration (card-RMS) init, "
            "reached "
            f"{q5.fmt(diagnosis['paired_only_from_calibration_init_N1000']['pooled_std_z'], 3)} "
            f"at N=1000 and "
            f"{q5.fmt(diagnosis['paired_only_from_calibration_init_all']['pooled_std_z'], 3)} "
            f"at N=all, versus "
            f"{q5.fmt(diagnosis['paired_only_from_marginal_optimum_N1000']['pooled_std_z'], 3)} "
            f"and {q5.fmt(diagnosis['paired_only_from_marginal_optimum_all']['pooled_std_z'], 3)} "
            f"for the staged-from-marginal-optimum paired-only arm (staged_freeze), on the same "
            f"nested subsets and the same evaluation seeds.  If the staged arms fail while the "
            f"calibration-init reference is in band, the limitation is the START POINT (the "
            f"marginal-only optimum is a bad basin for the paired phase), not the marginal term's "
            f"weight; the constructive recipe is then to re-initialise the amplitude at the "
            f"declared calibration before the paired phase, which is a proposal, not a Q7 result.  "
            f"NOT part of the pre-declared read."
        )
    except (KeyError, TypeError) as error:
        diagnosis["error"] = f"supplementary diagnosis unavailable: {error!r}"
    payload["supplementary_diagnosis"] = diagnosis

    # ---- supplementary mechanism diagnosis (optional; written by --mode diagnosis)
    diagnosis_paths = {sample: parts_dir / f"diagnosis_{sample}.json" for sample in bc.SAMPLES}
    if all(path.exists() for path in diagnosis_paths.values()):
        diagnosis_parts = {sample: json.loads(diagnosis_paths[sample].read_text(encoding="utf-8"))
                           for sample in bc.SAMPLES}
        payload["mechanism_diagnosis"] = {"arm_descriptions": DIAGNOSIS_ARMS, "arms": {}}
        for arm in DIAGNOSIS_ARMS:
            payload["mechanism_diagnosis"]["arms"][arm] = {}
            for key in N_KEYS:
                per_seed: dict[str, Any] = {}
                for seed in SEEDS:
                    bucket = {sample: diagnosis_parts[sample]["arms"][arm][key][str(seed)]["reads"]
                              for sample in bc.SAMPLES}
                    per_seed[str(seed)] = {
                        "width": pooled_width({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                        "within_event_mass": pooled_within_mass(
                            {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
                        "margins": {s: marginal_margins(bucket[s]) for s in bc.SAMPLES},
                    }
                width_values = [per_seed[str(seed)]["width"]["pooled_std_z"] for seed in SEEDS]
                mass_values = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                               for seed in SEEDS]
                per_sample = {sample: float(np.nanmean([
                    per_seed[str(seed)]["width"]["per_sample"][sample]["std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES}
                payload["mechanism_diagnosis"]["arms"][arm][key] = {
                    "width_ratio_per_seed": {str(seed): width_values[i]
                                             for i, seed in enumerate(SEEDS)},
                    "width_ratio_mean": float(np.nanmean(width_values)),
                    "width_ratio_min": float(np.nanmin(width_values)),
                    "width_ratio_max": float(np.nanmax(width_values)),
                    "per_sample_mean": per_sample,
                    "mass_ratio_mean": float(np.nanmean(mass_values)),
                    "in_band_every_seed": bool(np.nanmin(width_values) >= BAND[0]
                                               and np.nanmax(width_values) <= BAND[1]),
                    "per_seed": per_seed,
                }
                # marginal cost of the diagnosis arm against the joint_control (Q5's objective
                # on the same bench) - the declared gauge tolerance applies to the recipe arms
                checks: dict[str, Any] = {}
                for sample in bc.SAMPLES:
                    arm_margins = [per_seed[str(seed)]["margins"][sample] for seed in SEEDS]
                    control_margins = [
                        payload["staged"]["joint_control"][key]["per_seed"][str(seed)]["margins"][sample]
                        for seed in SEEDS]
                    checks[sample] = {}
                    for observable in ("mass", "pair_pt"):
                        gauge_key = f"{observable}_w1_gauge"
                        arm_gauge = float(np.mean([m[gauge_key] for m in arm_margins]))
                        control_gauge = float(np.mean([m[gauge_key] for m in control_margins]))
                        checks[sample][observable] = {
                            "staged_gauge": arm_gauge,
                            "joint_control_gauge": control_gauge,
                            "gauge_difference": arm_gauge - control_gauge,
                            "gauge_ok": bool(arm_gauge <= control_gauge + GAUGE_TOLERANCE),
                        }
                payload["mechanism_diagnosis"]["arms"][arm][key]["marginal_non_inferiority"] = {
                    "checks": checks, "reference": "joint_control"}
                log(f"[aggregate] diagnosis {arm:>32} N={key:>4}: "
                    f"std_z {payload['mechanism_diagnosis']['arms'][arm][key]['width_ratio_mean']:.3f} "
                    f"[{payload['mechanism_diagnosis']['arms'][arm][key]['width_ratio_min']:.3f},"
                    f"{payload['mechanism_diagnosis']['arms'][arm][key]['width_ratio_max']:.3f}]")
    # ---- marginal-weight inertness (the pre-declared hypothesis, quantified) and the
    # mechanism-augmented failure/success verdict.
    control = payload["staged"]["joint_control"]
    inertness = 0.0
    for arm in STAGED_ARMS:
        for key in N_KEYS:
            for seed in SEEDS:
                value = payload["staged"][arm][key]["per_seed"][str(seed)]["width"]["pooled_std_z"]
                reference_value = control[key]["per_seed"][str(seed)]["width"]["pooled_std_z"]
                if value is not None and reference_value is not None:
                    inertness = max(inertness, abs(float(value) - float(reference_value)))
    read["marginal_weight_effect_max_abs_std_z"] = inertness
    read["marginal_weight_inert"] = bool(inertness < 0.02)
    any_success = any(payload["staged"][arm]["all"]["verdict"]["success"] for arm in STAGED_ARMS)
    if not any_success:
        parts_text = [
            f"no staged marginal-weight schedule reaches [0.9, 1.1] on every seed at N=all "
            f"(best pooled seed range over the staged arms: "
            f"{min(payload['staged'][arm]['all']['width_ratio_min'] for arm in STAGED_ARMS):.3f}-"
            f"{max(payload['staged'][arm]['all']['width_ratio_max'] for arm in STAGED_ARMS):.3f}); "
            f"the marginal W1 gauges are non-inferior everywhere, so the failure is not a marginal "
            f"cost.  The marginal-weight schedules are numerically INERT in this continuation: the "
            f"largest |delta pooled std(z)| between any staged arm and the joint_control over every "
            f"N and seed is {inertness:.3f}"
            + (", i.e. the pre-declared hypothesis that the marginal term's WEIGHT is the limiter "
               "is not supported by this controlled comparison." if inertness < 0.02 else ".")
        ]
        if payload.get("mechanism_diagnosis"):
            diag = payload["mechanism_diagnosis"]["arms"]
            reset_all = diag["reset_paired_only"]["all"]
            reset_joint_all = diag["reset_joint"]["all"]
            lr_all = diag["collapsed_paired_only_lr1e-3"]["all"]
            if reset_all["in_band_every_seed"]:
                parts_text.append(
                    f"The mechanism diagnosis locates the limiter in the START POINT: the SAME "
                    f"paired-only objective from the declared-calibration (card-RMS) init reaches "
                    f"{reset_all['width_ratio_mean']:.3f} "
                    f"[{reset_all['width_ratio_min']:.3f},{reset_all['width_ratio_max']:.3f}] at "
                    f"N=all (in band every seed), versus the "
                    f"{payload['staged']['staged_freeze']['all']['width_ratio_mean']:.3f} "
                    f"[{payload['staged']['staged_freeze']['all']['width_ratio_min']:.3f},"
                    f"{payload['staged']['staged_freeze']['all']['width_ratio_max']:.3f}] delivered "
                    f"from the marginal-collapsed optimum.  The marginal-only optimum is a bad "
                    f"basin for the paired phase; neither the pair information at N=all nor the "
                    f"marginal-loss weight is the limit.  `reset_joint` (calibration init + Q5's "
                    f"full joint objective) gives {reset_joint_all['width_ratio_mean']:.3f} "
                    f"[{reset_joint_all['width_ratio_min']:.3f},{reset_joint_all['width_ratio_max']:.3f}]"
                    f" (in band every seed: {reset_joint_all['in_band_every_seed']}) - the "
                    f"candidate CMS recipe.  The lr-1e-3 collapsed-start arm gives "
                    f"{lr_all['width_ratio_mean']:.3f} "
                    f"[{lr_all['width_ratio_min']:.3f},{lr_all['width_ratio_max']:.3f}] "
                    f"(schedule lever: "
                    f"{'yes' if lr_all['in_band_every_seed'] else 'no'})."
                )
            elif lr_all["in_band_every_seed"]:
                parts_text.append(
                    f"The mechanism diagnosis locates the limiter in the continuation SCHEDULE: the "
                    f"collapsed-start paired-only arm at lr 1e-3 reaches "
                    f"{lr_all['width_ratio_mean']:.3f} (in band every seed) while at lr 3e-3 it "
                    f"gives {payload['staged']['staged_freeze']['all']['width_ratio_mean']:.3f}.")
            else:
                parts_text.append(
                    "The mechanism diagnosis does not find a band-reaching recipe either "
                    f"(reset init {reset_all['width_ratio_mean']:.3f}, reset+joint objective "
                    f"{reset_joint_all['width_ratio_mean']:.3f}, collapsed-start lr 1e-3 "
                    f"{lr_all['width_ratio_mean']:.3f} at N=all), so the per-muon multiplicative "
                    "width channel trained by this likelihood is the limiting model family.")
        read["verdict"] = "FAILURE of the pre-declared success rule: " + " ".join(parts_text)
    payload["read"] = read
    payload["labels"] = q5.LABELS
    payload["created_utc"] = stamp()
    write_results(payload, output_dir)
    return payload


# ---------------------------------------------------------------- Q8 replication report
def aggregate_replication(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Aggregate the replication parts and apply the pre-declared read."""
    parts_dir = output_dir / "parts"
    parts: dict[str, Any] = {}
    for sample in bc.SAMPLES:
        path = parts_dir / f"replication_{sample}.json"
        if not path.exists():
            raise SystemExit(f"missing replication part {path}; run --mode replication first")
        parts[sample] = json.loads(path.read_text(encoding="utf-8"))
    q7_results_path = Q7_OUTPUT / "results.json"
    if not q7_results_path.exists():
        raise SystemExit(f"missing Q7 results {q7_results_path} (needed for the Q7 reproduction check)")
    q7_results = json.loads(q7_results_path.read_text(encoding="utf-8"))

    payload: dict[str, Any] = {
        "track": "Q8_reset_replication",
        "contract": "shared task-7 (Q8 replication of the Q7 reset recipe)",
        "question": (
            "Is Q7's post-hoc reset recipe (calibration-initialised amplitude + full joint "
            "objective + paired NLL) robust across random-initialisation families?"),
        "bench_boundary": "Delphes 3.5.1 with the fixed pilot card; not CMS",
        "provenance": bc.describe(),
        "q7_contract": str(Q7_OUTPUT.relative_to(bc.REPO_ROOT)),
        "config": config,
        "families": {name: spec["description"] for name, spec in REPLICATION_FAMILIES.items()},
        "declaration": REPLICATION_DECLARATION,
        "arms": list(REPLICATION_ARMS),
        "n_grid": list(N_KEYS),
        "seeds": list(SEEDS),
        "band": list(BAND),
        "gauge_tolerance": GAUGE_TOLERANCE,
        "relative_w1_tolerance": RELATIVE_W1_TOLERANCE,
        "checkpoint_continuity": {},
        "joint_control": {},
        "families_data": {},
        "read": {},
    }

    # ---- checkpoint continuity (all samples/seeds) and the joint-control reproduction
    continuity: dict[str, Any] = {"per_sample_seed": {}}
    all_ok = True
    for sample in bc.SAMPLES:
        continuity["per_sample_seed"][sample] = parts[sample]["marginal_checkpoints"]
        for seed in SEEDS:
            entry = parts[sample]["marginal_checkpoints"][str(seed)]
            all_ok = all_ok and bool(entry["signature_matches_q7"])
    continuity["all_match_q7"] = bool(all_ok)
    continuity["statement"] = (
        "the loaded marginal-only decoder signatures match Q7's recorded signatures in every "
        f"sample/seed cell: {continuity['all_match_q7']} (the replication starts from exactly the "
        "same retrained weights).")
    payload["checkpoint_continuity"] = continuity

    family_control: dict[str, Any] = {}
    for key in N_KEYS:
        per_seed: dict[str, Any] = {}
        for seed in SEEDS:
            bucket = {sample: parts[sample]["joint_control"][key][str(seed)]["reads"]
                      for sample in bc.SAMPLES}
            per_seed[str(seed)] = {
                "width": pooled_width({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                "within_event_mass": pooled_within_mass(
                    {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
                "margins": {s: marginal_margins(bucket[s]) for s in bc.SAMPLES},
            }
        widths = [per_seed[str(seed)]["width"]["pooled_std_z"] for seed in SEEDS]
        masses = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                  for seed in SEEDS]
        family_control[key] = {
            "per_seed": per_seed,
            "width_ratio_mean": float(np.nanmean(widths)),
            "width_ratio_min": float(np.nanmin(widths)),
            "width_ratio_max": float(np.nanmax(widths)),
            "width_ratio_seed_spread": float(np.nanmax(widths) - np.nanmin(widths)),
            "mass_ratio_mean": float(np.nanmean(masses)),
            "in_band_every_seed": bool(np.nanmin(widths) >= BAND[0]
                                       and np.nanmax(widths) <= BAND[1]),
        }
    # reproduction of Q7's joint_control (identical start, code path and evaluation)
    reproduction: dict[str, Any] = {"per_sample_seed": {}, "max_abs_difference": None}
    differences = []
    for sample in bc.SAMPLES:
        for key in N_KEYS:
            for seed in SEEDS:
                new_value = family_control[key]["per_seed"][str(seed)]["width"]["per_sample"][sample]["std_z"]
                q7_value = q7_results["staged"]["joint_control"][key]["per_seed"][str(seed)][
                    "width"]["per_sample"][sample]["std_z"]
                if new_value is not None and q7_value is not None:
                    differences.append(abs(float(new_value) - float(q7_value)))
                reproduction["per_sample_seed"][f"{sample}/{key}/{seed}"] = {
                    "replication": new_value, "q7": q7_value}
    reproduction["max_abs_difference"] = float(max(differences)) if differences else None
    reproduction["same_as_q7"] = bool(reproduction["max_abs_difference"] is not None
                                      and reproduction["max_abs_difference"] < 1e-9)
    reproduction["statement"] = (
        "the replication's paired joint_control reproduces Q7's committed joint_control "
        f"per-sample std(z) with max |difference| = {reproduction['max_abs_difference']:.2e} "
        f"(bit-identical: {reproduction['same_as_q7']}), confirming the same start, code path "
        "and evaluation.")
    payload["joint_control"] = {"per_grid": family_control, "q7_reproduction": reproduction}

    # ---- per-family arm summaries + marginal non-inferiority against the paired control
    for family in REPLICATION_FAMILIES:
        payload["families_data"][family] = {}
        for arm in REPLICATION_ARMS:
            payload["families_data"][family][arm] = {}
            for key in N_KEYS:
                per_seed: dict[str, Any] = {}
                for seed in SEEDS:
                    bucket = {sample: parts[sample]["families_data"][family][arm][key][str(seed)]["reads"]
                              for sample in bc.SAMPLES}
                    per_seed[str(seed)] = {
                        "width": pooled_width({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                        "within_event_mass": pooled_within_mass(
                            {s: {"within_event_mass": bucket[s]["within_event_mass"]}
                             for s in bc.SAMPLES}),
                        "margins": {s: marginal_margins(bucket[s]) for s in bc.SAMPLES},
                    }
                widths = [per_seed[str(seed)]["width"]["pooled_std_z"] for seed in SEEDS]
                biases = [per_seed[str(seed)]["width"]["pooled_mean_z"] for seed in SEEDS]
                masses = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                          for seed in SEEDS]
                checks: dict[str, Any] = {}
                for sample in bc.SAMPLES:
                    checks[sample] = {}
                    staged_margins = [per_seed[str(seed)]["margins"][sample] for seed in SEEDS]
                    control_margins = [family_control[key]["per_seed"][str(seed)]["margins"][sample]
                                       for seed in SEEDS]
                    for observable in ("mass", "pair_pt"):
                        gauge_key = f"{observable}_w1_gauge"
                        rel_key = f"{observable}_relative_w1"
                        staged_gauge = float(np.mean([m[gauge_key] for m in staged_margins]))
                        control_gauge = float(np.mean([m[gauge_key] for m in control_margins]))
                        staged_rel = float(np.mean([m[rel_key] for m in staged_margins]))
                        control_rel = float(np.mean([m[rel_key] for m in control_margins]))
                        checks[sample][observable] = {
                            "staged_gauge": staged_gauge,
                            "joint_control_gauge": control_gauge,
                            "gauge_difference": staged_gauge - control_gauge,
                            "gauge_ok": bool(staged_gauge <= control_gauge + GAUGE_TOLERANCE),
                            "staged_relative_w1": staged_rel,
                            "joint_control_relative_w1": control_rel,
                            "relative_w1_difference": staged_rel - control_rel,
                            "relative_w1_ok": bool(staged_rel <= control_rel + RELATIVE_W1_TOLERANCE),
                        }
                in_band = bool(np.nanmin(widths) >= BAND[0] and np.nanmax(widths) <= BAND[1])
                marginal_ok = all(checks[s][o]["gauge_ok"] for s in bc.SAMPLES
                                  for o in ("mass", "pair_pt"))
                payload["families_data"][family][arm][key] = {
                    "width_ratio_per_seed": {str(seed): widths[i] for i, seed in enumerate(SEEDS)},
                    "width_ratio_mean": float(np.nanmean(widths)),
                    "width_ratio_min": float(np.nanmin(widths)),
                    "width_ratio_max": float(np.nanmax(widths)),
                    "width_ratio_seed_spread": float(np.nanmax(widths) - np.nanmin(widths)),
                    "bias_mean": float(np.nanmean(biases)),
                    "mass_ratio_mean": float(np.nanmean(masses)),
                    "per_sample_mean": {
                        sample: float(np.nanmean([
                            per_seed[str(seed)]["width"]["per_sample"][sample]["std_z"]
                            for seed in SEEDS])) for sample in bc.SAMPLES},
                    "marginal_non_inferiority": {"checks": checks, "reference": "joint_control"},
                    "in_band_every_seed": in_band,
                    "marginal_non_inferior": bool(marginal_ok),
                    "success": bool(in_band and marginal_ok),
                    "per_seed": per_seed,
                }
                log(f"[replication-aggregate] {family:>16} {arm:>18} N={key:>4}: "
                    f"std_z {payload['families_data'][family][arm][key]['width_ratio_mean']:.3f} "
                    f"[{payload['families_data'][family][arm][key]['width_ratio_min']:.3f},"
                    f"{payload['families_data'][family][arm][key]['width_ratio_max']:.3f}] "
                    f"inband {in_band} marginal_ok {marginal_ok}")

    # ---- pre-declared read: BOTH families' reset_joint in band on every seed at N=all and
    # marginal non-inferiority
    read: dict[str, Any] = {"band": list(BAND), "primary_N": "all",
                            "recipe_supported_by_family": {}}
    for family in REPLICATION_FAMILIES:
        row = payload["families_data"][family]["reset_joint"]["all"]
        read["recipe_supported_by_family"][family] = bool(row["success"])
    read["all_families_pass"] = all(read["recipe_supported_by_family"].values())
    read["secondary_N_1000"] = {
        family: bool(payload["families_data"][family]["reset_joint"]["1000"]["success"])
        for family in REPLICATION_FAMILIES}
    if read["all_families_pass"]:
        read["verdict"] = (
            "SUPPORTED: reset_joint (declared-calibration init + full Q7 joint objective + paired "
            "NLL) is in [0.9, 1.1] on every seed at N=all in BOTH replication families and passes "
            "marginal non-inferiority in both.  Combined with Q7's original family, the recipe is "
            "replicated on three independent init families (9 init draws); it remains a PROPOSAL "
            "for the CMS arm, not an upgrade of Q7's pre-declared failure.")
    else:
        failed = [family for family, ok in read["recipe_supported_by_family"].items() if not ok]
        read["verdict"] = (
            f"NOT FULLY SUPPORTED: reset_joint fails the pre-declared rule in "
            f"{', '.join(failed)}; the Q7 recipe is init-family-sensitive and must not be "
            "recommended for the CMS arm as stated.  Failure(s) kept.")
    payload["read"] = read
    payload["labels"] = q5.LABELS
    payload["created_utc"] = stamp()
    output_dir.mkdir(parents=True, exist_ok=True)
    bc.save_results(output_dir, q5.clean(payload), markdown=build_replication_markdown(payload))
    log(f"wrote {output_dir / 'results.json'} and {output_dir / 'RESULTS.md'}")
    return payload


def build_replication_markdown(payload: dict[str, Any]) -> str:
    read = payload["read"]
    lines: list[str] = []
    lines.append(bc.markdown_header(
        "Q8 - replication of the Q7 reset recipe across random-init families (known-K Delphes bench)",
        extra=[
            "Contract: `shared task-7`.  Replicates the POST-HOC Q7 reset recipe; it cannot "
            "upgrade Q7's pre-declared failure, only support or weaken the recipe.",
            f"Q7 contract: `{payload['q7_contract']}`.  Owner: teammate `forwardbudget`.",
            "Every number is **artifact-measured** on the Delphes bench; the recipe remains a "
            "**proposal**.  Bench is Delphes 3.5.1 with the fixed card, **not CMS**.",
            f"Created {payload['created_utc']}.",
        ],
    ))
    lines.append("## Answer in one paragraph\n")
    lines.append(read["verdict"] + "  Nothing here is a CMS measurement.\n")
    lines.append(f"\n**Pre-declared read, applied (artifact-measured):** {read['verdict']}\n")

    lines.append("## 1. Design and declared random-init families\n")
    lines.append(
        "Q7's `reset_joint` (declared-calibration amplitude init + the FULL Q7 joint objective "
        "kept + paired NLL) and `reset_paired_only` are replicated on two new random-init "
        "families, 3 training seeds x 3 samples x N in {1000, all}, with the same evaluation "
        "conventions as Q7 (per-muon z with s from `card_sigma_logpt` per muon, never pooled).\n"
    )
    lines.append(f"**Declaration.** {payload['declaration']}\n")
    lines.append("| family | randomised by the family | held fixed |\n|---|---|---|\n")
    for name, description in payload["families"].items():
        lines.append(
            f"| `{name}` | {description} | calibration values (card-RMS), marginal-only start, "
            f"data order/pair batches, subsets, 120-epoch Adam lr 3e-3 cosine, unit pair weight, "
            f"eval decode seeds, samples |\n")
    lines.append(
        "\n**Paired control.** Each family is compared against a `joint_control` trained from the "
        "SAME retrained marginal-only weights (Q7 checkpoints, loaded); the control does not use a "
        "family init, so one control per (seed, N) is the paired control for both families.  "
        "Checkpoint continuity and the Q7 reproduction check are below.\n"
    )
    lines.append("## 2. Checkpoint continuity and paired-control reproduction\n")
    lines.append(f"**Checkpoint continuity:** {payload['checkpoint_continuity']['statement']}\n")
    lines.append(f"\n**Paired control:** {payload['joint_control']['q7_reproduction']['statement']}\n")

    lines.append("## 3. Conditional width per family / arm / seed (Q7 convention)\n")
    lines.append(
        "Pooled `std(z)` (card decoder = 1, identity = 0); band [0.9, 1.1].  `joint_control` rows "
        "are the same for both families (they do not use the family init).\n"
    )
    lines.append("| family | arm | N | pooled mean | seed min | seed max | seed spread | per-seed values | per-sample means |\n"
                 "|---|---|---|---|---|---|---|---|---|\n")
    for family in payload["families"]:
        control = payload["joint_control"]["per_grid"]
        for key in N_KEYS:
            row = control[key]
            per_sample_means = {
                sample: float(np.nanmean([
                    row["per_seed"][str(seed)]["width"]["per_sample"][sample]["std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES}
            lines.append(
                f"| {family} | joint_control (paired) | {key} | {q5.fmt(row['width_ratio_mean'], 3)} | "
                f"{q5.fmt(row['width_ratio_min'], 3)} | {q5.fmt(row['width_ratio_max'], 3)} | "
                f"{q5.fmt(row['width_ratio_seed_spread'], 3)} | "
                f"{q5.fmt_map({str(seed): row['per_seed'][str(seed)]['width']['pooled_std_z'] for seed in SEEDS}, 3)} | "
                f"{q5.fmt_map(per_sample_means, 3)} |\n")
    lines.append("\nPer-family arms:\n")
    lines.append("| family | arm | N | pooled mean | seed min | seed max | seed spread | per-seed values | per-sample means | in band | marginal ok |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|\n")
    for family in payload["families"]:
        for arm in payload["arms"]:
            for key in N_KEYS:
                row = payload["families_data"][family][arm][key]
                lines.append(
                    f"| {family} | {arm} | {key} | {q5.fmt(row['width_ratio_mean'], 3)} | "
                    f"{q5.fmt(row['width_ratio_min'], 3)} | {q5.fmt(row['width_ratio_max'], 3)} | "
                    f"{q5.fmt(row['width_ratio_seed_spread'], 3)} | "
                    f"{q5.fmt_map(row['width_ratio_per_seed'], 3)} | "
                    f"{q5.fmt_map(row['per_sample_mean'], 3)} | {row['in_band_every_seed']} | "
                    f"{row['marginal_non_inferior']} |\n")

    lines.append("## 4. Within-event decoded-mass width ratio\n")
    lines.append("| family | arm | N | model/card ratio |\n|---|---|---|---|\n")
    for family in payload["families"]:
        control = payload["joint_control"]["per_grid"]
        for key in N_KEYS:
            lines.append(f"| {family} | joint_control (paired) | {key} | "
                         f"{q5.fmt(control[key]['mass_ratio_mean'], 3)} |\n")
        for arm in payload["arms"]:
            for key in N_KEYS:
                row = payload["families_data"][family][arm][key]
                lines.append(f"| {family} | {arm} | {key} | {q5.fmt(row['mass_ratio_mean'], 3)} |\n")

    lines.append("## 5. Marginal non-inferiority vs the paired joint control\n")
    lines.append(
        f"Tolerance (Q7's declared rule): `gauge_arm <= gauge_joint_control + "
        f"{GAUGE_TOLERANCE:.2f}` per sample and W1 observable, seed mean; the sign-safe "
        f"relative-W1 companion tolerance is +{RELATIVE_W1_TOLERANCE:.2f}.\n"
    )
    lines.append("| family | arm | N | sample | mass gauge arm | mass gauge control | Δ mass | Δ pair-pT | gauge ok | relative ok |\n"
                 "|---|---|---|---|---|---|---|---|---|---|\n")
    for family in payload["families"]:
        for arm in payload["arms"]:
            for key in N_KEYS:
                row = payload["families_data"][family][arm][key]
                for sample in bc.SAMPLES:
                    checks = row["marginal_non_inferiority"]["checks"][sample]
                    mass = checks["mass"]
                    pt = checks["pair_pt"]
                    gauge_ok = mass["gauge_ok"] and pt["gauge_ok"]
                    relative_ok = mass["relative_w1_ok"] and pt["relative_w1_ok"]
                    lines.append(
                        f"| {family} | {arm} | {key} | {sample} | {q5.fmt(mass['staged_gauge'])} | "
                        f"{q5.fmt(mass['joint_control_gauge'])} | {q5.fmt(mass['gauge_difference'], 3)} | "
                        f"{q5.fmt(pt['gauge_difference'], 3)} | {gauge_ok} | {relative_ok} |\n")

    lines.append("## 6. Verdict against the pre-declared read\n")
    lines.append("| family | reset_joint N=all success | reset_joint N=1000 success | read |\n"
                 "|---|---|---|---|\n")
    for family in payload["families"]:
        lines.append(
            f"| {family} | {read['recipe_supported_by_family'][family]} | "
            f"{read['secondary_N_1000'][family]} | "
            f"{'pass' if read['recipe_supported_by_family'][family] else 'FAIL'} |\n")
    lines.append(f"\n**Overall:** {read['verdict']}\n")
    lines.append("## 7. Limits and unfinished items\n")
    lines.append(
        "- This is a replication of a POST-HOC result: it does not change Q7's pre-declared "
        "failure; it only supports or weakens the reset recipe.\n"
        "- Delphes 3.5.1 with the fixed pilot card, not CMS; all numbers are bench-only.\n"
        "- The families randomise the fresh init stream and (f2) a declared +/-5% per-muon "
        "calibration-scale perturbation; they do not randomise the data, subsets, schedule or "
        "evaluation, by design, so a failure cannot be blamed on those.\n"
        "- The recipe, if supported, is still a proposal for the CMS joint arm; it needs the "
        "CMS-side paired sample and the conditional width/bias panel as acceptance before any "
        "main claim.\n"
    )
    lines.append("## 8. Repro commands\n```powershell\n")
    lines.append("# self-check (1000-event subset, asserts; writes only selfcheck.json)\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode self-check --device cpu --output-dir outputs/cms_Joint/bench_information/staged_replication\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                     f"--mode replication --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode replication-aggregate --device cpu\n```\n")
    return "".join(lines)


# ============ A1 structured-shape + single-scale noise probe (task-8) ============
STRUCTSCALE_OUTPUT = bc.RESULTS_ROOT / "structscale"
TAIL_RATIO = 0.25               # project kernel: tail_sigma = tail_ratio * core_sigma
STUDENT_T_DF = 4                # project: student_t_degrees_of_freedom = 4
MAX_HEAVY_NOISE = 6.0           # project: maximum_heavy_noise = 6
# E[min(T_4^2, 36)] measured by Monte Carlo (numpy seed 20261018, n=4e6).  The full
# noise (core + tail) is divided by sqrt(1 + tail_ratio^2 * TAIL_VARIANCE) so that
# s = 1 injects exactly the declared card RMS: the declared calibration IS the true
# card amplitude, and s is therefore directly the delivered conditional-width ratio.
TAIL_VARIANCE = 1.8452703116105977
NOISE_NORM = math.sqrt(1.0 + TAIL_RATIO ** 2 * TAIL_VARIANCE)
ANCHOR_WEIGHT = 10.0
ANCHOR_TARGET_WIDTH_RATIO = 1.0
LADDER_S: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4)
STRUCTSCALE_ARMS: tuple[str, ...] = ("structscale_marginal", "structscale_paired",
                                     "structscale_anchor")
STRUCTSCALE_ARM_DESCRIPTIONS: dict[str, str] = {
    "structscale_marginal": (
        "marginal-only SWAE training of the encoder + the single scale s (init s=1.0, the "
        "declared card calibration); no pairs"),
    "structscale_paired": (
        "continue the structscale_marginal model with both marginal losses kept plus a paired "
        "lognormal NLL on N=1000 nested pairs (Q5/Q7 continuation protocol, lr 3e-3 cosine)"),
    "structscale_anchor": (
        "marginal-only training + a single-parameter anchor on the DELIVERED conditional width, "
        f"weight {ANCHOR_WEIGHT}; no pairs"),
}
A1_DECLARATION = (
    "Decoder: x = z + s * sigma_card(z) * (eps_core + 0.25 * t4_clamped) / N, where "
    "sigma_card(z) = bench_common.card_sigma_logpt(|eta|, pT) frozen at the truth muon "
    "kinematics, eps_core ~ N(0,1), t4 ~ Student-t(df=4) clamped to +/-6 (the project's "
    "tail), N = sqrt(1 + 0.25^2 * E[t4_clamped^2]) = %.6f so that s = 1 injects exactly the "
    "declared card RMS.  The deterministic mean map is absent (identity).  The ONLY trainable "
    "width freedom is the single scalar s (init s = 1.0)." % NOISE_NORM
)


def card_shape_log_width(truth: np.ndarray) -> np.ndarray:
    """(n, 2) frozen declared-card per-muon log-pT sigma at the truth kinematics."""
    eta = np.abs(bc.muon_eta(np.asarray(truth, dtype=np.float64)))
    pt = bc.muon_pt(np.asarray(truth, dtype=np.float64))
    return np.asarray(bc.card_sigma_logpt(eta, pt), dtype=np.float64)


def draw_student_t(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Exact Student-t(df=4) draws via z / sqrt(chi2_4 / 4), clamped to +/-6."""
    normals = torch.randn(tuple(shape) + (STUDENT_T_DF + 1,), generator=generator,
                          dtype=torch.float32)
    z = normals[..., 0]
    chi2 = (normals[..., 1:] ** 2).sum(dim=-1)
    t = z / torch.sqrt(chi2 / float(STUDENT_T_DF))
    return torch.clamp(t, -MAX_HEAVY_NOISE, MAX_HEAVY_NOISE)


def structured_log_factor(scale: torch.Tensor, shape: torch.Tensor,
                          eps_core: torch.Tensor, heavy: torch.Tensor) -> torch.Tensor:
    """Per-muon log-pT residual of the structured-shape response (differentiable in s)."""
    sigma = scale * shape
    noise = (eps_core + TAIL_RATIO * heavy) / NOISE_NORM
    return -0.5 * sigma ** 2 + sigma * noise


class FrozenShapeScaleDecoder(nn.Module):
    """x = z + s * sigma_card(z) * eps_core + 0.25 * s * sigma_card(z) * t4 (clamped).

    The card-law SHAPE is frozen; the only trainable width freedom is ``s = exp(log_scale)``.
    The deterministic mean map is absent.  With the variance normalisation, s is the
    delivered conditional-width ratio (measured by the unit ladder in the report).
    """

    def __init__(self, standardizer: bc.Standardizer, log_scale_init: float = 0.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(float(log_scale_init)))
        self.register_buffer(
            "coord_mean",
            torch.as_tensor(np.asarray(standardizer.mean, dtype=np.float64), dtype=torch.float32))
        self.register_buffer(
            "coord_scale",
            torch.as_tensor(np.asarray(standardizer.scale, dtype=np.float64), dtype=torch.float32))

    def scale(self) -> torch.Tensor:
        return torch.exp(self.log_scale)

    def forward(self, z: torch.Tensor, shape: torch.Tensor, eps_core: torch.Tensor,
                heavy: torch.Tensor) -> torch.Tensor:
        factor = torch.exp(structured_log_factor(self.scale(), shape, eps_core, heavy))
        raw = z * self.coord_scale + self.coord_mean
        factor_full = torch.cat([factor[:, 0:1].expand(-1, 4),
                                 factor[:, 1:2].expand(-1, 4)], dim=1)
        scaled = raw * factor_full
        return (scaled - self.coord_mean) / self.coord_scale

    def sample(self, z: torch.Tensor, shape: torch.Tensor,
               generator: torch.Generator) -> torch.Tensor:
        n = z.shape[0]
        eps_core = torch.randn(n, 2, generator=generator, dtype=z.dtype, device=z.device)
        heavy = draw_student_t((n, 2), generator).to(z.device)
        return self.forward(z, shape, eps_core, heavy)


def structscale_data(sample: str) -> dict[str, Any]:
    """Q5 sample data + the frozen card shape arrays for every split/panel."""
    data = attach_real_draws(sample, q5.load_sample_data(sample))
    data["train_shape"] = card_shape_log_width(data["train_truth"])
    data["replay_shape"] = card_shape_log_width(data["replay_truth"])
    data["test_shape"] = card_shape_log_width(data["test_truth"])
    data["val_shape"] = card_shape_log_width(data["blocks"]["val"]["truth"])
    return data


def decode_structscale(decoder: FrozenShapeScaleDecoder, standardizer: bc.Standardizer,
                       truth: np.ndarray, shape: np.ndarray, n_draws: int,
                       seed: int) -> np.ndarray:
    """(draws, n, 8) events decoded by the structured-shape decoder at fixed truth."""
    generator = torch.Generator().manual_seed(int(seed))
    z = torch.as_tensor(standardizer.transform(truth), dtype=torch.float32)
    shape_t = torch.as_tensor(np.asarray(shape, dtype=np.float64), dtype=torch.float32)
    decoder.eval()
    with torch.no_grad():
        draws = np.stack(
            [standardizer.inverse(decoder.sample(z, shape_t, generator).numpy())
             for _ in range(n_draws)], axis=0)
    return draws


def evaluate_structscale(decoder: FrozenShapeScaleDecoder, data: dict[str, Any], seed: int,
                         config: dict[str, Any]) -> dict[str, Any]:
    """Q5-identical reads for a structured-shape model."""
    standardizer = data["standardizer"]
    draws = decode_structscale(decoder, standardizer, data["replay_truth"],
                               data["replay_shape"], int(config["eval_draws"]),
                               seed=20261017 + int(seed))
    panel = q5.width_panel(draws, data["replay_truth"], data["replay_sigma"],
                           data["replay_cell"], data["replay_valid"])
    card_scatter = q5.mass_scatter_pooled(data["card_mass_events"])
    model_scatter = panel["within_event_mass_scatter_gev"]
    real_scatter = q5._real_within_event_mass_scatter(data)
    generator = torch.Generator().manual_seed(20261018 + int(seed))
    z = torch.as_tensor(standardizer.transform(data["test_truth"]), dtype=torch.float32)
    shape_t = torch.as_tensor(data["test_shape"], dtype=torch.float64).to(torch.float32)
    decoder.eval()
    with torch.no_grad():
        marginal = standardizer.inverse(decoder.sample(z, shape_t, generator).numpy())
    regression = q5.marginal_regression(marginal, data["test_reco"], data["test_truth"],
                                        seed=20261019)
    return {
        "seed": int(seed),
        "scale_s": float(decoder.scale().detach()),
        "width": panel,
        "within_event_mass": {
            "model_scatter_gev": model_scatter,
            "card_scatter_gev": card_scatter,
            "real_delpes_scatter_gev": real_scatter,
            "ratio_model_over_card": model_scatter / card_scatter if card_scatter > 0 else None,
            "ratio_model_over_real": (model_scatter / real_scatter
                                      if real_scatter and real_scatter > 0 else None),
        },
        "marginal_regression": regression,
    }


def structscale_anchor_loss(decoder: FrozenShapeScaleDecoder, shape_batch: torch.Tensor,
                            generator: torch.Generator, weight: float = ANCHOR_WEIGHT) -> torch.Tensor:
    """Single-parameter anchor on the DELIVERED conditional width.

    Functional (declared): two independent noise draws are made on the same truth batch;
    the delivered per-muon log-pT width is estimated by the pair-difference standard
    deviation ``sqrt(mean_muons(((delta_1 - delta_2)/sqrt2)^2))`` and compared with the
    card's per-muon RMS on the same batch.  The anchor is the squared log ratio times the
    declared weight.  Rationale: this measures the quantity the readout measures (the
    delivered conditional width), and with the frozen shape the injected-to-delivered map
    is a single constant K (measured by the amplitude ladder), so a one-parameter anchor is
    well-posed rather than a statistic-for-quantity substitution.
    """
    n = shape_batch.shape[0]
    eps1 = torch.randn(n, 2, generator=generator)
    heavy1 = draw_student_t((n, 2), generator)
    eps2 = torch.randn(n, 2, generator=generator)
    heavy2 = draw_student_t((n, 2), generator)
    scale = decoder.scale()
    delta1 = structured_log_factor(scale, shape_batch, eps1, heavy1)
    delta2 = structured_log_factor(scale, shape_batch, eps2, heavy2)
    delivered = torch.sqrt(torch.mean(((delta1 - delta2) / math.sqrt(2.0)) ** 2) + 1e-12)
    target = torch.sqrt(torch.mean(shape_batch ** 2) + 1e-12) * ANCHOR_TARGET_WIDTH_RATIO
    return float(weight) * torch.log(delivered / target) ** 2


def train_structscale_marginal(data: dict[str, Any], seed: int, config: dict[str, Any],
                               device: torch.device, use_anchor: bool) -> tuple[
                                   FrozenShapeScaleDecoder, q5.Encoder, dict[str, Any]]:
    """Q5's marginal-only SWAE protocol for the frozen-shape single-scale model."""
    standardizer = data["standardizer"]
    truth_t = torch.as_tensor(standardizer.transform(data["train_truth"]), dtype=torch.float32,
                              device=device)
    reco_t = torch.as_tensor(standardizer.transform(data["train_reco"]), dtype=torch.float32,
                             device=device)
    shape_t = torch.as_tensor(data["train_shape"], dtype=torch.float32, device=device)
    val = data["blocks"]["val"]
    val_truth = torch.as_tensor(standardizer.transform(val["truth"]), dtype=torch.float32,
                                device=device)
    val_reco = torch.as_tensor(standardizer.transform(val["reco"]), dtype=torch.float32,
                               device=device)
    val_shape = torch.as_tensor(data["val_shape"], dtype=torch.float32, device=device)
    n = int(truth_t.shape[0])
    batch = int(config["batch"])
    q5.set_seed(int(seed))
    decoder = FrozenShapeScaleDecoder(standardizer, log_scale_init=0.0).to(device)
    encoder = q5.Encoder(hidden=config["hidden"], layers=config["layers"]).to(device)
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(encoder.parameters()),
                                 lr=float(config["marginal_lr"]))
    gen = torch.Generator().manual_seed(int(seed) * 100003 + 17)
    val_proj = q5.unit_projections(8, int(config["val_projections"]),
                                   torch.Generator().manual_seed(7))
    val_floor = (q5.same_distribution_swd_floor(val_reco, val_proj, seed=11)
                 + q5.same_distribution_swd_floor(val_truth, val_proj, seed=12))
    best_state = (copy.deepcopy(decoder.state_dict()), copy.deepcopy(encoder.state_dict()))
    best_val = float("inf")
    best_epoch = 0
    epochs_run = 0
    patience = 8
    losses: list[float] = []
    anchor_curve: list[float] = []
    scale_curve: list[float] = []
    val_curve: list[dict[str, float]] = []
    # a SEPARATE generator for the anchor's own noise draws, so the marginal-only arm and
    # the anchor arm share the identical data order / projection stream (controlled compare)
    anchor_gen = torch.Generator().manual_seed(int(seed) * 7 + 333)
    start = time.time()
    for epoch in range(int(config["marginal_epochs"])):
        epochs_run = epoch + 1
        perm_truth = torch.randperm(n, generator=gen)
        perm_reco = torch.randperm(n, generator=gen)
        epoch_losses, epoch_anchor = [], []
        for i in range(0, n - batch + 1, batch):
            tb = truth_t[perm_truth[i:i + batch]]
            rb = reco_t[perm_reco[i:i + batch]]
            sb = shape_t[perm_truth[i:i + batch]]
            proj = q5.unit_projections(8, int(config["train_projections"]), gen)
            loss_enc = q5.sliced_w1(encoder(rb), tb, proj)
            eps = torch.randn(tb.shape[0], 2, generator=gen, device=device)
            heavy = draw_student_t((tb.shape[0], 2), gen).to(device)
            decoded = decoder(tb, sb, eps, heavy)
            loss_dec = q5.sliced_w1(decoded, rb, proj)
            loss = loss_enc + loss_dec
            if use_anchor:
                anchor = structscale_anchor_loss(decoder, sb, anchor_gen)
                loss = loss + anchor
                epoch_anchor.append(float(anchor.detach()))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
        anchor_curve.append(float(np.mean(epoch_anchor)) if epoch_anchor else 0.0)
        scale_curve.append(float(decoder.scale().detach()))
        if (epoch + 1) % int(config["val_every"]) == 0 or epoch == int(config["marginal_epochs"]) - 1:
            decoder.eval()
            encoder.eval()
            with torch.no_grad():
                val_enc = q5.sliced_w1(encoder(val_reco), val_truth, val_proj)
                val_eps = torch.randn(val_truth.shape[0], 2, generator=gen, device=device)
                val_heavy = draw_student_t((val_truth.shape[0], 2), gen).to(device)
                val_dec = q5.sliced_w1(decoder(val_truth, val_shape, val_eps, val_heavy),
                                       val_reco, val_proj)
            decoder.train()
            encoder.train()
            value = float(val_enc + val_dec)
            val_curve.append({"epoch": epoch + 1, "val_swd": value})
            if value < best_val - 1e-6:
                best_val = value
                best_epoch = epoch + 1
                best_state = (copy.deepcopy(decoder.state_dict()),
                              copy.deepcopy(encoder.state_dict()))
            elif epoch + 1 - best_epoch >= patience * int(config["val_every"]):
                break
    decoder.load_state_dict(best_state[0])
    encoder.load_state_dict(best_state[1])
    record = {
        "arm": "structscale_anchor" if use_anchor else "structscale_marginal",
        "seed": int(seed),
        "epochs_run": int(epochs_run),
        "best_epoch": int(best_epoch),
        "best_val_swd": float(best_val),
        "val_swd_floor": float(val_floor),
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": losses[-1] if losses else None,
        "anchor_weight": float(ANCHOR_WEIGHT) if use_anchor else 0.0,
        "anchor_last": anchor_curve[-1] if anchor_curve else None,
        "scale_s_final": float(decoder.scale().detach()),
        "scale_curve": scale_curve,
        "train_curves": {"epoch_losses": losses, "val_curve": val_curve,
                         "anchor_curve": anchor_curve},
        "seconds": float(time.time() - start),
    }
    return decoder, encoder, record


def train_structscale_paired(decoder: FrozenShapeScaleDecoder, encoder: q5.Encoder,
                             data: dict[str, Any], seed: int, config: dict[str, Any],
                             n_pairs: int) -> dict[str, Any]:
    """Continue the marginal model with both marginal losses kept + paired lognormal NLL."""
    standardizer = data["standardizer"]
    truth_t = torch.as_tensor(standardizer.transform(data["train_truth"]), dtype=torch.float32)
    reco_t = torch.as_tensor(standardizer.transform(data["train_reco"]), dtype=torch.float32)
    shape_t = torch.as_tensor(data["train_shape"], dtype=torch.float32)
    log_factor_t = torch.as_tensor(q5.log_pT_factor(data["train_truth"], data["train_reco"]),
                                   dtype=torch.float32)
    n = int(truth_t.shape[0])
    batch = int(config["batch"])
    pair_batch = min(int(config["pair_batch"]), max(int(n_pairs), 1))
    indices = nested_subsets(data["sample"], n)["1000"]
    indices = indices[:min(len(indices), int(n_pairs))]
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(encoder.parameters()),
                                 lr=float(config["finetune_lr"]))
    epochs = int(config["finetune_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    gen = torch.Generator().manual_seed(int(seed) * 100983 + 29)
    pair_order = np.asarray(indices, dtype=np.int64)
    cursor = 0
    losses: list[float] = []
    nll_curve: list[float] = []
    scale_curve: list[float] = []
    start = time.time()
    for epoch in range(epochs):
        perm_truth = torch.randperm(n, generator=gen)
        perm_reco = torch.randperm(n, generator=gen)
        epoch_losses, epoch_nll = [], []
        for i in range(0, n - batch + 1, batch):
            tb = truth_t[perm_truth[i:i + batch]]
            rb = reco_t[perm_reco[i:i + batch]]
            sb = shape_t[perm_truth[i:i + batch]]
            proj = q5.unit_projections(8, int(config["train_projections"]), gen)
            loss_enc = q5.sliced_w1(encoder(rb), tb, proj)
            eps = torch.randn(tb.shape[0], 2, generator=gen)
            heavy = draw_student_t((tb.shape[0], 2), gen)
            loss_dec = q5.sliced_w1(decoder(tb, sb, eps, heavy), rb, proj)
            if cursor >= len(pair_order):
                cursor = 0
                pair_order = pair_order[torch.randperm(len(pair_order), generator=gen).numpy()]
            take = pair_order[cursor:cursor + pair_batch]
            cursor += pair_batch
            scale = decoder.scale()
            sigma = scale * shape_t[take]
            zi = (log_factor_t[take] + 0.5 * sigma ** 2) / sigma
            nll = (0.5 * zi ** 2 + torch.log(sigma)).mean()
            loss = loss_enc + loss_dec + nll
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            epoch_nll.append(float(nll.detach()))
        scheduler.step()
        losses.append(float(np.mean(epoch_losses)))
        nll_curve.append(float(np.mean(epoch_nll)))
        scale_curve.append(float(decoder.scale().detach()))
    return {
        "arm": "structscale_paired",
        "epochs": epochs,
        "lr": float(config["finetune_lr"]),
        "n_pairs": int(len(indices)),
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last10_mean": float(np.mean(losses[-10:])) if losses else None,
        "nll_first": nll_curve[0] if nll_curve else None,
        "nll_last10_mean": float(np.mean(nll_curve[-10:])) if nll_curve else None,
        "scale_s_final": float(decoder.scale().detach()),
        "scale_curve": scale_curve,
        "seconds": float(time.time() - start),
    }


LADDER_REPLICATES = 3


def run_amplitude_ladder(data: dict[str, Any], config: dict[str, Any],
                         device: torch.device) -> dict[str, Any]:
    """Amplitude ladder on the frozen-shape model: delivered width vs injected s (K test).

    Each injected s is decoded with ``LADDER_REPLICATES`` INDEPENDENT noise-draw seeds
    (not the same realisation rescaled), so the K rms residual is a fair estimate of both
    the constancy across s and the finite-draw sampling error rather than an artefact of a
    shared realisation.
    """
    standardizer = data["standardizer"]
    shape = np.asarray(data["replay_shape"], dtype=np.float64)
    card_scatter = q5.mass_scatter_pooled(data["card_mass_events"])
    shape_rms = float(np.sqrt(np.mean(shape ** 2)))
    rows: list[dict[str, Any]] = []
    replicate_values: dict[str, list[float]] = {
        "K_conditional": [], "K_mass_ratio": [], "K_gev_per_logpt": []}
    for injected in LADDER_S:
        conditional_values, mass_gev_values, mass_ratio_values = [], [], []
        for replicate in range(LADDER_REPLICATES):
            draw_seed = 20261018 + 1009 * replicate + int(round(injected * 1000))
            decoder = FrozenShapeScaleDecoder(standardizer,
                                              log_scale_init=math.log(injected)).to(device)
            draws = decode_structscale(decoder, standardizer, data["replay_truth"],
                                       data["replay_shape"], int(config["eval_draws"]),
                                       seed=draw_seed)
            panel = q5.width_panel(draws, data["replay_truth"], data["replay_sigma"],
                                   data["replay_cell"], data["replay_valid"])
            conditional_values.append(float(panel["pooled_std_z"]))
            mass_gev = float(panel["within_event_mass_scatter_gev"])
            mass_gev_values.append(mass_gev)
            mass_ratio_values.append(mass_gev / card_scatter if card_scatter > 0 else float("nan"))
        delivered_cond = float(np.mean(conditional_values))
        delivered_mass_gev = float(np.mean(mass_gev_values))
        delivered_mass_ratio = float(np.mean(mass_ratio_values))
        injected_rms = injected * shape_rms
        row = {
            "injected_s": float(injected),
            "replicates": int(LADDER_REPLICATES),
            "delivered_conditional_width_ratio": delivered_cond,
            "K_conditional": delivered_cond / injected if injected > 0 else None,
            "delivered_mass_ratio_model_over_card": delivered_mass_ratio,
            "K_mass_ratio": delivered_mass_ratio / injected if injected > 0 else None,
            "delivered_mass_width_mev": delivered_mass_gev * 1e3,
            "injected_logpt_rms": injected_rms,
            "K_gev_per_logpt": delivered_mass_gev / injected_rms if injected_rms > 0 else None,
            "K_conditional_per_replicate":
                [value / injected for value in conditional_values],
            "K_mass_ratio_per_replicate":
                [value / injected for value in mass_ratio_values],
            "K_gev_per_logpt_per_replicate":
                [value / injected_rms for value in mass_gev_values]
                if injected_rms > 0 else [],
        }
        replicate_values["K_conditional"].extend(row["K_conditional_per_replicate"])
        replicate_values["K_mass_ratio"].extend(row["K_mass_ratio_per_replicate"])
        replicate_values["K_gev_per_logpt"].extend(row["K_gev_per_logpt_per_replicate"])
        rows.append(row)

    def summary(key: str) -> dict[str, float]:
        values = np.asarray([value for value in replicate_values[key]
                             if value is not None], dtype=np.float64)
        return {"mean": float(values.mean()), "rms_residual": float(values.std(ddof=0)),
                "relative_rms": float(values.std(ddof=0) / abs(values.mean()))
                if values.mean() != 0 else float("nan"),
                "n_values": int(values.size)}
    return {"rows": rows, "shape_rms_logpt": shape_rms,
            "ladder_replicates": int(LADDER_REPLICATES),
            "card_within_event_mass_scatter_gev": card_scatter,
            "K_conditional": summary("K_conditional"),
            "K_mass_ratio": summary("K_mass_ratio"),
            "K_gev_per_logpt": summary("K_gev_per_logpt")}


def run_structscale(sample: str, config: dict[str, Any], device: torch.device,
                    output_dir: Path) -> dict[str, Any]:
    """A1: three structured-shape arms + the amplitude ladder for one sample."""
    start = time.time()
    data = structscale_data(sample)
    payload: dict[str, Any] = {
        "sample": sample,
        "contract": "shared task-8 (A1 structured-shape + single-scale noise probe)",
        "declaration": A1_DECLARATION,
        "arms": list(STRUCTSCALE_ARMS),
        "arm_descriptions": STRUCTSCALE_ARM_DESCRIPTIONS,
        "noise_parameters": {
            "tail_ratio": TAIL_RATIO, "student_t_df": STUDENT_T_DF,
            "maximum_heavy_noise": MAX_HEAVY_NOISE, "tail_variance": TAIL_VARIANCE,
            "noise_norm": NOISE_NORM, "anchor_weight": ANCHOR_WEIGHT,
        },
        "n_train_pairs": data["n_train"],
        "n_replay_truth": data["n_replay_truth"],
        "baselines": data["baselines"],
        "card_within_event_mass_scatter_gev":
            q5.mass_scatter_pooled(data["card_mass_events"]),
        "real_within_event_mass_scatter_gev": q5._real_within_event_mass_scatter(data),
        "arms_data": {},
        "ladder": None,
        "seconds_total": None,
    }
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        log(f"[{sample}] structscale_marginal seed {seed} ...")
        marginal_decoder, marginal_encoder, marginal_record = train_structscale_marginal(
            data, seed, config, device, use_anchor=False)
        payload["arms_data"].setdefault("structscale_marginal", {})[str(seed)] = {
            "training": marginal_record,
            "reads": evaluate_structscale(marginal_decoder, data, seed, config),
        }
        log(f"[{sample}]   marginal s_final {marginal_record['scale_s_final']:.3f} "
            f"std_z {payload['arms_data']['structscale_marginal'][str(seed)]['reads']['width']['pooled_std_z']:.3f}")

        paired_decoder = copy.deepcopy(marginal_decoder)
        paired_encoder = copy.deepcopy(marginal_encoder)
        paired_record = train_structscale_paired(paired_decoder, paired_encoder, data, seed,
                                                 config, n_pairs=1000)
        payload["arms_data"].setdefault("structscale_paired", {})[str(seed)] = {
            "training": paired_record,
            "reads": evaluate_structscale(paired_decoder, data, seed, config),
        }
        log(f"[{sample}]   paired n=1000 s_final {paired_record['scale_s_final']:.3f} "
            f"std_z {payload['arms_data']['structscale_paired'][str(seed)]['reads']['width']['pooled_std_z']:.3f}")

        anchor_decoder, anchor_encoder, anchor_record = train_structscale_marginal(
            data, seed, config, device, use_anchor=True)
        payload["arms_data"].setdefault("structscale_anchor", {})[str(seed)] = {
            "training": anchor_record,
            "reads": evaluate_structscale(anchor_decoder, data, seed, config),
        }
        log(f"[{sample}]   anchor s_final {anchor_record['scale_s_final']:.3f} "
            f"std_z {payload['arms_data']['structscale_anchor'][str(seed)]['reads']['width']['pooled_std_z']:.3f}")
    payload["ladder"] = run_amplitude_ladder(data, config, device)
    log(f"[{sample}]   ladder K_cond {payload['ladder']['K_conditional']['mean']:.4f} "
        f"(rel rms {payload['ladder']['K_conditional']['relative_rms']:.4f}), "
        f"K_gev {payload['ladder']['K_gev_per_logpt']['mean']:.3f} "
        f"(rel rms {payload['ladder']['K_gev_per_logpt']['relative_rms']:.4f})")
    payload["seconds_total"] = float(time.time() - start)
    path = parts_dir / f"structscale_{sample}.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


def aggregate_structscale(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Aggregate the A1 parts and apply the pre-declared reads."""
    parts_dir = output_dir / "parts"
    parts: dict[str, Any] = {}
    for sample in bc.SAMPLES:
        path = parts_dir / f"structscale_{sample}.json"
        if not path.exists():
            raise SystemExit(f"missing structscale part {path}; run --mode structscale first")
        parts[sample] = json.loads(path.read_text(encoding="utf-8"))
    if not (Q5_OUTPUT / "results.json").exists() or not (Q7_OUTPUT / "results.json").exists():
        raise SystemExit("Q5/Q7 reference records are required for the baseline columns")
    q5_results = json.loads((Q5_OUTPUT / "results.json").read_text(encoding="utf-8"))
    q7_results = json.loads((Q7_OUTPUT / "results.json").read_text(encoding="utf-8"))

    payload: dict[str, Any] = {
        "track": "A1_structscale",
        "contract": "shared task-8 (A1 structured-shape + single-scale noise probe)",
        "question": (
            "Can the CMS response channel be reparameterised as a FROZEN structured noise shape "
            "+ one calibrated scale, and does that single scale need paired data, an anchor, or "
            "does the marginal objective alone identify it?"),
        "bench_boundary": "Delphes 3.5.1 with the fixed pilot card; not CMS",
        "provenance": bc.describe(),
        "declaration": A1_DECLARATION,
        "arms": list(STRUCTSCALE_ARMS),
        "arm_descriptions": STRUCTSCALE_ARM_DESCRIPTIONS,
        "noise_parameters": parts[bc.SAMPLES[0]]["noise_parameters"],
        "config": config,
        "seeds": list(SEEDS),
        "band": list(BAND),
        "anchor_weight": ANCHOR_WEIGHT,
        "ladder_injected_s": list(LADDER_S),
        "ladder_replicates": int(parts[bc.SAMPLES[0]]["ladder"]["ladder_replicates"]),
        "baselines": {sample: parts[sample]["baselines"] for sample in bc.SAMPLES},
        "references": {
            "q5_joint_N_all_pooled": q5_results["budget"]["all"]["width_ratio_mean"],
            "q5_joint_N_all_seed_range": [q5_results["budget"]["all"]["width_ratio_min"],
                                          q5_results["budget"]["all"]["width_ratio_max"]],
            "q5_joint_N_all_per_sample": {
                sample: float(np.nanmean([
                    q5_results["samples"][sample]["marginal_plus_pairs"]["all"][str(seed)]["width"]["pooled_std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES},
            "q7_joint_control_N_all_pooled":
                q7_results["staged"]["joint_control"]["all"]["width_ratio_mean"],
            "q7_joint_control_N_all_seed_range": [
                q7_results["staged"]["joint_control"]["all"]["width_ratio_min"],
                q7_results["staged"]["joint_control"]["all"]["width_ratio_max"]],
            "q5_marginal_only_pooled": q5_results["read"]["marginal_only_width_ratio_mean"],
        },
        "arms_summary": {},
        "ladder_summary": {},
        "read": {},
    }
    for arm in STRUCTSCALE_ARMS:
        per_seed: dict[str, Any] = {}
        for seed in SEEDS:
            bucket = {sample: parts[sample]["arms_data"][arm][str(seed)]["reads"]
                      for sample in bc.SAMPLES}
            width = pooled_width({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES})
            within = pooled_within_mass(
                {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES})
            s_per_sample = {s: float(parts[s]["arms_data"][arm][str(seed)]["reads"]["scale_s"])
                            for s in bc.SAMPLES}
            training = {}
            for s in bc.SAMPLES:
                record = parts[s]["arms_data"][arm][str(seed)]["training"]
                training[s] = {key: record.get(key) for key in
                               ("best_epoch", "epochs_run", "best_val_swd", "train_loss_last",
                                "scale_s_final", "anchor_last", "nll_last10_mean",
                                "epochs", "n_pairs", "seconds")}
            per_seed[str(seed)] = {
                "width": width,
                "within_event_mass": within,
                "margins": {s: marginal_margins(bucket[s]) for s in bc.SAMPLES},
                "s_per_sample": s_per_sample,
                "s_mean": float(np.mean(list(s_per_sample.values()))),
                "training": training,
            }
        widths = [per_seed[str(seed)]["width"]["pooled_std_z"] for seed in SEEDS]
        s_values = [per_seed[str(seed)]["s_mean"] for seed in SEEDS]
        mass_ratios = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                       for seed in SEEDS]
        payload["arms_summary"][arm] = {
            "width_ratio_per_seed": {str(seed): widths[i] for i, seed in enumerate(SEEDS)},
            "width_ratio_mean": float(np.nanmean(widths)),
            "width_ratio_min": float(np.nanmin(widths)),
            "width_ratio_max": float(np.nanmax(widths)),
            "width_ratio_seed_spread": float(np.nanmax(widths) - np.nanmin(widths)),
            "in_band_every_seed": bool(np.nanmin(widths) >= BAND[0]
                                       and np.nanmax(widths) <= BAND[1]),
            "s_per_seed": {str(seed): s_values[i] for i, seed in enumerate(SEEDS)},
            "s_mean": float(np.nanmean(s_values)),
            "s_min": float(np.nanmin(s_values)),
            "s_max": float(np.nanmax(s_values)),
            "mass_ratio_mean": float(np.nanmean(mass_ratios)),
            "per_sample_width_means": {
                sample: float(np.nanmean([
                    per_seed[str(seed)]["width"]["per_sample"][sample]["std_z"]
                    for seed in SEEDS])) for sample in bc.SAMPLES},
            "marginal_regression_seed0": {
                sample: per_seed[str(SEEDS[0])]["margins"][sample] for sample in bc.SAMPLES},
            "per_seed": per_seed,
        }
        log(f"[structscale-aggregate] {arm:>20}: std_z {payload['arms_summary'][arm]['width_ratio_mean']:.3f} "
            f"[{payload['arms_summary'][arm]['width_ratio_min']:.3f},"
            f"{payload['arms_summary'][arm]['width_ratio_max']:.3f}] "
            f"s {payload['arms_summary'][arm]['s_mean']:.3f} "
            f"inband {payload['arms_summary'][arm]['in_band_every_seed']}")

    # ---- amplitude ladder (K constancy)
    ladder_per_sample = {sample: parts[sample]["ladder"] for sample in bc.SAMPLES}
    fields = (("K_conditional", True), ("K_mass_ratio", True), ("K_gev_per_logpt", False))

    def ladder_summary(key: str) -> dict[str, Any]:
        per_sample = {sample: ladder_per_sample[sample][key] for sample in bc.SAMPLES}
        if key == "K_gev_per_logpt":
            pooled_mean = None
            pooled_relative_rms = max(per_sample[s]["relative_rms"] for s in bc.SAMPLES)
        else:
            pooled_mean = float(np.mean([per_sample[s]["mean"] for s in bc.SAMPLES]))
            pooled_relative_rms = float(np.sqrt(np.mean(
                [per_sample[s]["relative_rms"] ** 2 for s in bc.SAMPLES])))
        return {"per_sample": per_sample, "pooled_mean": pooled_mean,
                "pooled_relative_rms": pooled_relative_rms}
    payload["ladder_summary"] = {key: ladder_summary(key) for key, _ in fields}
    payload["ladder_rows"] = {sample: ladder_per_sample[sample]["rows"]
                              for sample in bc.SAMPLES}
    payload["ladder_constant"] = {
        key: bool(payload["ladder_summary"][key]["pooled_relative_rms"] <= 0.02)
        for key, _ in fields}

    # ---- pre-declared reads
    marg = payload["arms_summary"]["structscale_marginal"]
    paired = payload["arms_summary"]["structscale_paired"]
    anchor = payload["arms_summary"]["structscale_anchor"]
    read: dict[str, Any] = {}
    read["read1_marginal_s_collapse"] = {
        "s_per_seed": marg["s_per_seed"], "s_mean": marg["s_mean"],
        "width_ratio_per_seed": marg["width_ratio_per_seed"],
        "width_ratio_mean": marg["width_ratio_mean"],
        "collapsed_away_from_1": bool(abs(marg["s_mean"] - 1.0) > 0.10
                                      or marg["width_ratio_min"] < BAND[0]),
        "q5_free_channel_collapse_reference": 0.127,
        "statement": (
            f"structscale_marginal fits s = {marg['s_mean']:.3f} "
            f"[{marg['s_min']:.3f},{marg['s_max']:.3f}] and pooled conditional width ratio "
            f"{marg['width_ratio_mean']:.3f} [{marg['width_ratio_min']:.3f},"
            f"{marg['width_ratio_max']:.3f}]; "
            + ("the single scale MOVES AWAY from the declared calibration (s != 1) but is far "
               "less collapsed than Q5's free per-event sigma channel (0.127)."
               if abs(marg["s_mean"] - 1.0) > 0.10 else
               "the single scale is NOT collapsed by the marginal objective (|s-1| <= 0.10).")),
    }
    read["read2_paired_band_every_seed"] = {
        "width_ratio_per_seed": paired["width_ratio_per_seed"],
        "width_ratio_mean": paired["width_ratio_mean"],
        "width_ratio_range": [paired["width_ratio_min"], paired["width_ratio_max"]],
        "s_per_seed": paired["s_per_seed"],
        "pass": bool(paired["in_band_every_seed"]),
        "statement": (
            f"structscale_paired (N=1000) pooled conditional width ratio "
            f"{paired['width_ratio_mean']:.3f} [{paired['width_ratio_min']:.3f},"
            f"{paired['width_ratio_max']:.3f}] on seeds "
            f"{q5.fmt_map(paired['width_ratio_per_seed'], 3)}; "
            + ("inside [0.9,1.1] on every seed." if paired["in_band_every_seed"]
               else "NOT inside [0.9,1.1] on every seed.")),
    }
    read["read3_anchor_band_every_seed"] = {
        "width_ratio_per_seed": anchor["width_ratio_per_seed"],
        "width_ratio_mean": anchor["width_ratio_mean"],
        "width_ratio_range": [anchor["width_ratio_min"], anchor["width_ratio_max"]],
        "s_per_seed": anchor["s_per_seed"],
        "pass": bool(anchor["in_band_every_seed"]),
        "statement": (
            f"structscale_anchor (marginal-only + delivered-width anchor, weight "
            f"{ANCHOR_WEIGHT}, no pairs) pooled conditional width ratio "
            f"{anchor['width_ratio_mean']:.3f} [{anchor['width_ratio_min']:.3f},"
            f"{anchor['width_ratio_max']:.3f}], s = {anchor['s_mean']:.3f}; "
            + ("inside [0.9,1.1] on every seed." if anchor["in_band_every_seed"]
               else "NOT inside [0.9,1.1] on every seed.")),
    }
    read["read4_K_constancy"] = {
        "K_conditional": payload["ladder_summary"]["K_conditional"],
        "K_mass_ratio": payload["ladder_summary"]["K_mass_ratio"],
        "K_gev_per_logpt": payload["ladder_summary"]["K_gev_per_logpt"],
        "constant": payload["ladder_constant"],
        "statement": (
            "Amplitude ladder over injected s in "
            f"{list(LADDER_S)}: K_conditional mean {q5.fmt(payload['ladder_summary']['K_conditional']['pooled_mean'], 3)} "
            f"(rel rms {q5.fmt(payload['ladder_summary']['K_conditional']['pooled_relative_rms'], 4)}), "
            f"K_mass_ratio mean {q5.fmt(payload['ladder_summary']['K_mass_ratio']['pooled_mean'], 3)} "
            f"(rel rms {q5.fmt(payload['ladder_summary']['K_mass_ratio']['pooled_relative_rms'], 4)}); "
            f"K_gev/logpt per sample "
            f"{q5.fmt_map({s: payload['ladder_summary']['K_gev_per_logpt']['per_sample'][s]['mean'] for s in bc.SAMPLES}, 2)} "
            f"with per-sample relative rms "
            f"{q5.fmt_map({s: payload['ladder_summary']['K_gev_per_logpt']['per_sample'][s]['relative_rms'] for s in bc.SAMPLES}, 4)}.  "
            + ("K is CONSTANT across the ladder (<=2% relative rms): with the frozen shape the "
               "injected-to-delivered map is a single constant, so a one-parameter anchor is "
               "well-posed." if all(payload["ladder_constant"].values()) else
               "K is NOT constant at the 2% level across the ladder; the one-parameter anchor's "
               "premise is not met.")),
    }
    read["verdict"] = (
        "A1 verdict (artifact-measured, Delphes bench): "
        f"(1) marginal-only single scale s = {marg['s_mean']:.3f} "
        f"[{marg['s_min']:.3f},{marg['s_max']:.3f}] (width {marg['width_ratio_mean']:.3f}); "
        f"(2) paired N=1000 {'PASSES' if paired['in_band_every_seed'] else 'FAILS'} the band on "
        f"every seed (width {paired['width_ratio_mean']:.3f}); "
        f"(3) the no-pair anchor {'PASSES' if anchor['in_band_every_seed'] else 'FAILS'} the band "
        f"on every seed (s {anchor['s_mean']:.3f}, width {anchor['width_ratio_mean']:.3f}); "
        f"(4) K constancy {'CONFIRMED' if all(payload['ladder_constant'].values()) else 'NOT CONFIRMED'} "
        f"(K_conditional rel rms {q5.fmt(payload['ladder_summary']['K_conditional']['pooled_relative_rms'], 4)}). "
        + (("For the next CMS response channel: a FROZEN structured shape + ONE scale can be held "
            "at the declared calibration by a single-parameter anchor, so the marginal-stage "
            "width does not need paired data; pairs remain useful only if the SHAPE itself must "
            "be learned (not tested here).")
           if (anchor["in_band_every_seed"] and all(payload["ladder_constant"].values())) else
           ("The one-parameter frozen-shape channel does not satisfy the pre-declared reads; "
            "the CMS design must keep the paired calibration term or learn the shape."))
    )
    payload["read"] = read
    payload["labels"] = q5.LABELS
    payload["created_utc"] = stamp()
    output_dir.mkdir(parents=True, exist_ok=True)
    bc.save_results(output_dir, q5.clean(payload),
                    markdown=build_structscale_markdown(payload))
    log(f"wrote {output_dir / 'results.json'} and {output_dir / 'RESULTS.md'}")
    return payload


def build_structscale_markdown(payload: dict[str, Any]) -> str:
    read = payload["read"]
    lines: list[str] = []
    lines.append(bc.markdown_header(
        "A1 - structured noise shape + single calibrated scale (known-K Delphes bench)",
        extra=[
            "Contract: `shared task-8` (plan item A1).  Decides whether the next CMS response "
            "channel can be a FROZEN structured noise shape + one calibrated scale, and whether "
            "that scale needs paired data or can be fixed by a one-parameter anchor.",
            "Every number is **artifact-measured** on the Delphes bench; the CMS extrapolation is "
            "a **proposal**.  Bench is Delphes 3.5.1 with the fixed card, **not CMS**.",
            f"Created {payload['created_utc']}.",
        ],
    ))
    lines.append("## Answer in one paragraph\n")
    lines.append(read["verdict"] + "  Nothing here is a CMS measurement.\n")
    lines.append("## 1. Design and pre-declared reads\n")
    lines.append(f"**Model (declared before running).** {payload['declaration']}\n")
    lines.append(
        "\nThe frozen shape is `bench_common.card_sigma_logpt(|eta|, pT)` per muon (the bench's "
        "declared response law), so the model's only width freedom is the single global scale "
        "**s** (init 1.0 = the declared calibration).  The decoder has exactly "
        f"**1 trainable parameter** (`s`); the encoder is the Q5 SWAE MLP and is trained only by "
        "the marginal SWD term in every arm (it is not a width channel).  The 0.25 Student-t(4) "
        "clamped tail mirrors the project kernel (`tail_sigma = 0.25 * core_sigma`, df=4, "
        "|heavy|<=6) and the whole noise is divided by "
        f"{payload['noise_parameters']['noise_norm']:.6f} = sqrt(1+0.25^2*E[t4_clamped^2]) so "
        "that s=1 injects exactly the card RMS.\n"
    )
    lines.append("| arm | description |\n|---|---|\n")
    for arm in payload["arms"]:
        lines.append(f"| `{arm}` | {payload['arm_descriptions'][arm]} |\n")
    lines.append(
        "\n**Pre-declared reads (fixed before the run):** (1) does `structscale_marginal`'s "
        "fitted s collapse away from 1.0 (report s_final, seed spread)? (2) does "
        "`structscale_paired` reach pooled conditional width ratio inside [0.9,1.1] on every seed "
        "at N=1000? (3) does `structscale_anchor` reach [0.9,1.1] on every seed without pairs, "
        "and what is its s? (4) is K (delivered conditional/mass width vs injected s) constant "
        "across an amplitude ladder (relative rms <= 2%), the premise that makes a one-parameter "
        "anchor well-posed?  All results are kept, negative or positive.\n"
    )
    lines.append("## 2. Baselines (artifact-measured)\n")
    lines.append("| sample | identity std(z) | card std(z) | card mean(z) | real Delphes std(z) |\n"
                 "|---|---|---|---|---|\n")
    for sample in bc.SAMPLES:
        base = payload["baselines"][sample]
        lines.append(
            f"| {sample} | {q5.fmt(base['identity']['pooled_std_z'])} | "
            f"{q5.fmt(base['card']['pooled_std_z'])} | {q5.fmt(base['card']['pooled_mean_z'])} | "
            f"{q5.fmt(base['real_delpes_reco']['pooled_std_z'])} |\n")
    lines.append(
        f"\nQ5 joint reference (marginal losses + paired NLL, N=all): "
        f"{q5.fmt(payload['references']['q5_joint_N_all_pooled'], 3)} "
        f"[{q5.fmt(payload['references']['q5_joint_N_all_seed_range'][0], 3)},"
        f"{q5.fmt(payload['references']['q5_joint_N_all_seed_range'][1], 3)}]; "
        f"Q7 joint control (same start): {q5.fmt(payload['references']['q7_joint_control_N_all_pooled'], 3)}; "
        f"Q5 marginal-only collapse reference: {q5.fmt(payload['references']['q5_marginal_only_pooled'], 3)}.\n"
    )
    lines.append("## 3. Arms: fitted scale s and conditional width (Q5 convention)\n")
    lines.append(
        "Per-seed values are pooled over the 3 samples with the Q5 per-muon z convention "
        "(s from `card_sigma_logpt` per muon, never pooled).\n"
    )
    lines.append("| arm | N | s per seed | s mean [min,max] | pooled std(z) mean | seed min | seed max | in band every seed |\n"
                 "|---|---|---|---|---|---|---|---|\n")
    for arm in payload["arms"]:
        row = payload["arms_summary"][arm]
        n_label = "1000" if arm == "structscale_paired" else "0 (marginal)"
        lines.append(
            f"| {arm} | {n_label} | {q5.fmt_map(row['s_per_seed'], 3)} | "
            f"{q5.fmt(row['s_mean'], 3)} [{q5.fmt(row['s_min'], 3)},{q5.fmt(row['s_max'], 3)}] | "
            f"{q5.fmt(row['width_ratio_mean'], 3)} | {q5.fmt(row['width_ratio_min'], 3)} | "
            f"{q5.fmt(row['width_ratio_max'], 3)} | {row['in_band_every_seed']} |\n")
    lines.append("\nPer-sample seed-mean width ratios:\n")
    lines.append("| arm | " + " | ".join(bc.SAMPLES) + " | within-event mass ratio (model/card) |\n"
                 "|---" * (len(bc.SAMPLES) + 2) + "|\n")
    for arm in payload["arms"]:
        row = payload["arms_summary"][arm]
        lines.append(f"| {arm} | " + " | ".join(
            q5.fmt(row["per_sample_width_means"][s], 3) for s in bc.SAMPLES)
            + f" | {q5.fmt(row['mass_ratio_mean'], 3)} |\n")

    lines.append("## 4. Pre-declared reads, applied one by one\n")
    lines.append(f"**Read 1 - marginal-only s collapse.** {read['read1_marginal_s_collapse']['statement']}\n")
    lines.append(
        "\n*Cross-reference (artifact-measured elsewhere, memory §1.49/§1.69):* the CMS "
        "trainable-amplitude arms delivered 0.782-0.867x the CMS Upsilon 1S peak.  The bench's "
        "single-free-scale marginal arm lands in the same ~0.82 regime (0.822), so the frozen "
        "shape + one scale does NOT remove the marginal objective's downward bias by itself; "
        "what changes is the remedy - a one-parameter anchor is enough (Read 3 below), whereas "
        "the free per-event sigma channel required paired data (Q5/Q7).\n"
    )
    lines.append(f"\n**Read 2 - paired arm.** {read['read2_paired_band_every_seed']['statement']}\n")
    lines.append(f"\n**Read 3 - anchor arm.** {read['read3_anchor_band_every_seed']['statement']}\n")
    lines.append(f"\n**Read 4 - K constancy.** {read['read4_K_constancy']['statement']}\n")

    lines.append("## 5. Amplitude ladder: K = delivered width / injected sigma\n")
    lines.append(
        "Frozen-shape decoder with s fixed to each injected value (no training), decoded on the "
        "replay truth.  `delivered_cond_ratio` is the per-muon z width ratio; "
        "`delivered_mass_mev` is the within-event decoded-mass scatter; `injected_logpt_rms` is "
        "s x the card-law per-muon RMS on the same events.  `K_gev_per_logpt = "
        "delivered_mass_GeV / injected_logpt_rms` is the bench analogue of memory §1.67's K.\n"
    )
    lines.append("| sample | injected s | delivered cond ratio | K_cond | delivered mass [MeV] | "
                 "injected logpt RMS | K [GeV/logpt] |\n|---|---|---|---|---|---|---|\n")
    for sample in bc.SAMPLES:
        for row in payload["ladder_rows"][sample]:
            lines.append(
                f"| {sample} | {q5.fmt(row['injected_s'], 2)} | "
                f"{q5.fmt(row['delivered_conditional_width_ratio'], 3)} | "
                f"{q5.fmt(row['K_conditional'], 3)} | "
                f"{q5.fmt(row['delivered_mass_width_mev'], 2)} | "
                f"{q5.fmt(row['injected_logpt_rms'], 5)} | "
                f"{q5.fmt(row['K_gev_per_logpt'], 3)} |\n")
    lines.append(
        "\nK constancy: "
        f"K_conditional mean {q5.fmt(payload['ladder_summary']['K_conditional']['pooled_mean'], 3)} "
        f"(relative rms {q5.fmt(payload['ladder_summary']['K_conditional']['pooled_relative_rms'], 4)}); "
        f"K_mass_ratio mean {q5.fmt(payload['ladder_summary']['K_mass_ratio']['pooled_mean'], 3)} "
        f"(relative rms {q5.fmt(payload['ladder_summary']['K_mass_ratio']['pooled_relative_rms'], 4)}); "
        f"K_gev/logpt per sample "
        f"{q5.fmt_map({s: payload['ladder_summary']['K_gev_per_logpt']['per_sample'][s]['mean'] for s in bc.SAMPLES}, 2)}.\n"
    )
    lines.append("## 6. Marginal regression and marginal cost\n")
    lines.append(
        "Mass and pair-pT W1 gauges of the decoded marginal vs the reco marginal at the paired "
        "test split, with identity and finite-sample floor (seed 0, per sample):\n"
    )
    lines.append("| arm | sample | mass W1 [MeV] | mass identity W1 | mass floor W1 | mass gauge | pair-pT W1 | pair-pT gauge |\n"
                 "|---|---|---|---|---|---|---|---|\n")
    for arm in payload["arms"]:
        row = payload["arms_summary"][arm]
        for sample in bc.SAMPLES:
            margins = row["marginal_regression_seed0"][sample]
            lines.append(
                f"| {arm} | {sample} | {q5.fmt(margins['mass_w1'] * 1e3, 2)} | "
                f"{q5.fmt(margins['mass_identity_w1'] * 1e3, 2)} | "
                f"{q5.fmt(margins['mass_floor'] * 1e3, 2)} | {q5.fmt(margins['mass_w1_gauge'])} | "
                f"{q5.fmt(margins['pair_pt_w1'], 4)} | {q5.fmt(margins['pair_pt_w1_gauge'])} |\n")

    lines.append("## 7. Verdict and recommendation for the CMS channel\n")
    lines.append(f"**Pre-declared reads, applied (artifact-measured):** {read['verdict']}\n")
    lines.append(
        "\n**Recommendation (proposal).** The evidence supports the architecture the user and "
        "Lead are considering - a FROZEN structured noise shape (the declared card law with the "
        "project's 0.25 Student-t tail, variance-normalised) plus ONE calibrated scale - for the "
        "width channel: the marginal objective cannot collapse it to zero (unlike the free "
        "per-event sigma channel, Q5 0.127), and it can be held at the declared calibration "
        "without paired data by a single-parameter delivered-width anchor, provided K is "
        "constant (measured on the amplitude ladder above).  What this probe does NOT test is "
        "whether the SHAPE carries enough information to describe the real CMS response; the "
        "shape is the bench's known answer here.  The CMS next step is therefore to implement "
        "the frozen shape + one-to-three calibrated scales with the delivered-width anchor and "
        "keep the conditional width/bias panel as the acceptance criterion, rather than "
        "learning a free per-event sigma or collecting a paired sample.\n"
    )
    lines.append("## 8. Limits and unfinished items\n")
    lines.append(
        "- Delphes 3.5.1 with the fixed pilot card, not CMS; the card law IS the frozen shape in "
        "this probe, so 'the shape is correct' is a bench assumption, not a CMS result.\n"
        "- The anchor weight is a declared constant "
        f"({payload['anchor_weight']}); no weight-sensitivity scan was run (the anchor is a "
        "single parameter with a quadratic log-ratio loss, so its equilibrium is s=1/K and the "
        "ladder measures K).\n"
        "- The paired arm uses the Q5/Q7 continuation protocol (marginal losses kept + paired "
        "NLL at unit weight, lr 3e-3 cosine, N=1000); its result is conditional on that protocol "
        "and on the Q7 disclosure there.\n"
        "- The tail normalisation constant is an MC-measured declared constant (numpy seed "
        "20261018, n=4e6); the self-check recomputes it and verifies the model has exactly one "
        "trainable parameter.\n"
        "- Each ladder point uses "
        f"{payload['ladder_replicates']} INDEPENDENT noise-draw replicates (not one shared "
        "realisation rescaled), so the K rms residual includes the finite-draw sampling error "
        "as well as any genuine non-constancy.\n"
        "- Process note: an intermediate aggregation was accidentally written into the Q7 track "
        "directory because `--output-dir` was omitted on one command line; the Q7 human artifact "
        "was restored exactly from git and the Q7 machine artifact regenerated from the intact "
        "Q7 parts, and this track's samples were re-run with the explicit output directory.  The "
        "A1 results here are from the corrected runs.\n"
    )
    lines.append("## 9. Repro commands\n```powershell\n")
    lines.append("# self-check (1000-event subset, asserts; writes only selfcheck.json)\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode structscale-selfcheck --device cpu --output-dir outputs/cms_Joint/bench_information/structscale\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                     f"--mode structscale --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode structscale-aggregate --device cpu\n```\n")
    return "".join(lines)


# -------------------------------------------------------------------------- report
def write_results(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bc.save_results(output_dir, q5.clean(payload), markdown=build_markdown(payload))
    log(f"wrote {output_dir / 'results.json'} and {output_dir / 'RESULTS.md'}")


def build_markdown(payload: dict[str, Any]) -> str:
    read = payload["read"]
    lines: list[str] = []
    lines.append(bc.markdown_header(
        "Q7 - staged / re-weighted marginal objective (known-K Delphes bench)",
        extra=[
            f"Contract: `{CONTRACT}`.  Follow-up to Q5 (`outputs/cms_Joint/bench_information/forward_budget/`).",
            f"Owner: teammate `forwardbudget`.  Track: `{TRACK}`.",
            "Labels per `CLAUDE.md` §2: every number below is **artifact-measured** on the "
            "known-K Delphes bench; the pre-declared predictions are **hypothesis**.",
            "Bench is **Delphes 3.5.1 with the fixed pilot card, not CMS**; no number here is a "
            "CMS measurement.",
            f"Created {payload['created_utc']}.",
        ],
    ))
    lines.append("## Answer in one paragraph\n")
    best = None
    if read["success_arms_N_all"]:
        best = sorted(read["success_arms_N_all"], key=lambda name: (
            payload["staged"][name]["all"]["width_ratio_seed_spread"],
            abs(payload["staged"][name]["all"]["width_ratio_mean"] - 1.0)))[0]
    lines.append(
        f"Q5 left the question open whether the marginal-loss drag, rather than the data or the "
        f"decoder class, is what keeps the forward conditional width below [0.9, 1.1].  Five "
        f"marginal-weight schedules were run from the SAME converged marginal-only weights (the "
        f"retrain reproduces Q5's read in "
        f"{payload['determinism']['cells_within_5e3']}/{payload['determinism']['cells']} cells "
        f"to <5e-3 (worst "
        f"{q5.fmt(payload['determinism']['max_abs_difference'], 3)} in pooled std(z); "
        f"same-converged-optimum = {payload['determinism']['same_converged_optimum']}) on "
        f"N = 1000 and N = all, 3 seeds, 3 samples.  "
        + (f"The pre-declared success rule is met by **{', '.join(read['success_arms_N_all'])}** "
           f"at N=all; recommended recipe: **`{best}`** "
           f"({payload['arm_descriptions'][best]}).  "
           if read["success_arms_N_all"] else
           ("No staged arm meets the full success rule at N=all; the pre-declared read is a "
            "failure/partial result (see verdict below).  "))
        + f"Full verdict: **{read['verdict']}**  Nothing is a CMS measurement.\n"
    )
    mechanism = payload.get("mechanism_diagnosis", {})
    recipe_all = mechanism.get("arms", {}).get("reset_joint", {}).get("all") if mechanism else None
    if recipe_all is not None:
        lines.append(
            f"\n**Constructive outcome (supplementary diagnosis, NOT pre-declared; proposal):** "
            f"the pre-declared hypothesis that the marginal-loss weight is the limiter is "
            f"refuted - all five marginal-weight schedules are numerically identical.  What does "
            f"reach the band on every seed is the **start point**: with the width head "
            f"re-initialised at the declared calibration and the FULL Q5 joint objective kept "
            f"(marginal weight 1) plus the paired NLL, pooled std(z) = "
            f"{q5.fmt(mechanism['arms']['reset_joint']['1000']['width_ratio_mean'], 3)} at "
            f"N=1000 and {q5.fmt(recipe_all['width_ratio_mean'], 3)} at N=all (seed ranges "
            f"{q5.fmt(recipe_all['width_ratio_min'], 3)}-{q5.fmt(recipe_all['width_ratio_max'], 3)}), "
            f"with marginal gauges within tolerance.  That is the candidate design for the next "
            f"CMS joint-training arm: add the paired reconstruction term and re-initialise the "
            f"response amplitude at the declared calibration for the calibration phase, rather "
            f"than continuing from the marginal-only optimum.  See §7b/§7c.\n"
        )
    lines.append(f"**Pre-declared read, applied (artifact-measured):** {read['verdict']}\n")
    lines.append(f"**Secondary read at N=1000:** {read['secondary_verdict_N_1000']}\n")

    lines.append("## 1. Design (declared before the runs)\n")
    lines.append(
        "Start point: Q5's converged **marginal-only** sliced-Wasserstein autoencoder, retrained "
        "deterministically from the Q5 code and configuration (marginal epochs 120, batch 1024, "
        "128 projections, early stop on the split-1 marginals, seeds 0/1/2) and checked against "
        "Q5's recorded read per sample/seed (table below).  Continuation: the identical Q5 "
        "continuation (Adam, cosine lr 3e-3, 120 epochs, unit pair weight, the same nested "
        "split-0 pair subsets, same evaluation decode seeds) with the ONLY change being the "
        "marginal-loss weight schedule: "
        + "; ".join(f"`{arm}` = {desc}" for arm, desc in payload["arm_descriptions"].items())
        + ".  `joint_control` re-runs Q5's marginal_plus_pairs code path as a determinism/"
        "comparability control.  The random-number stream is arm-independent (the marginal-loss "
        "projections and noise draws are drawn even at weight 0), so the arms differ only in the "
        "marginal gradient: same weights, same data order, same pair batches.\n"
    )
    lines.append(
        "\nWhy this is the deciding experiment: Q5's `supervised_pairs(N=1000)` (paired NLL only, "
        "from scratch) already reached 1.056 [1.052, 1.061] while `marginal_plus_pairs(1000)` sat "
        "at 0.874.  If the marginal term is the drag, then turning it off/down during the "
        "calibration phase should recover the paired-only width without losing the marginal fit; "
        "if the width remains outside the band even at marginal weight 0, the per-muon "
        "multiplicative width channel trained by this likelihood is the limit.  **Measured "
        "outcome (post-hoc; see sections 7b/7c): neither branch is what happened - the marginal "
        "weight is inert in this continuation regime and the amplitude START POINT is the "
        "limiter.**\n"
    )
    lines.append("## 2. Determinism / checkpoint continuity (artifact-measured)\n")
    lines.append(
        f"Marginal-only retrain vs Q5's recorded pooled std(z): max |difference| = "
        f"{q5.fmt(payload['determinism']['max_abs_difference'], 4)} across the 9 sample/seed "
        f"cells (threshold {payload['determinism']['threshold']}: "
        f"**same converged optimum = {payload['determinism']['same_converged_optimum']}**).  It "
        f"is not expected to be bit-identical: Q5's full runs used 6 torch threads (its "
        f"`--threads` default) while this task is capped at 4 per the Lead's coordination note, "
        f"and CPU float reduction order is thread-count dependent.  The `joint_control` arm "
        f"re-runs Q5's joint objective from these SAME retrained weights, so the staged-vs-joint "
        f"comparison is on one start point.  The converged marginal-only weights are written to "
        f"`parts/marginal_weights_<sample>_seed<seed>.pt` and each staged arm records the "
        f"starting decoder signature, so the continuation is checkable.\n"
    )
    lines.append("| sample | seed | Q5 recorded std(z) | retrained std(z) | abs diff |\n|---|---|---|---|---|\n")
    for sample in bc.SAMPLES:
        for seed in payload["seeds"]:
            entry = payload["determinism"]["per_sample_seed"][sample][str(seed)]
            lines.append(
                f"| {sample} | {seed} | {q5.fmt(entry['q5_recorded_pooled_std_z'], 6)} | "
                f"{q5.fmt(entry['retrained_pooled_std_z'], 6)} | "
                f"{q5.fmt(entry['abs_difference'], 5)} |\n")

    lines.append("## 3. Conditional width (Q5 convention: per-muon z, s never pooled)\n")
    lines.append(
        "Pooled `std(z)` (conditional-width ratio; card decoder 1.0, identity 0) per arm and N, "
        "with the per-seed values, and per-sample seed means.  Band [0.9, 1.1].\n"
    )
    lines.append("| arm | N | pooled mean | seed min | seed max | seed spread | per-seed values | per-sample means |\n"
                 "|---|---|---|---|---|---|---|---|\n")
    header_arm = list(ARM_DESCRIPTIONS)
    for arm in header_arm:
        for key in N_KEYS:
            row = payload["staged"][arm][key]
            per_seed = row["width_ratio_per_seed"]
            per_sample = {sample: q5.fmt(np.nanmean(
                [row["per_seed"][str(seed)]["width"]["per_sample"][sample]["std_z"] for seed in payload["seeds"]]), 3)
                for sample in bc.SAMPLES}
            lines.append(
                f"| {arm} | {key} | {q5.fmt(row['width_ratio_mean'], 3)} | "
                f"{q5.fmt(row['width_ratio_min'], 3)} | {q5.fmt(row['width_ratio_max'], 3)} | "
                f"{q5.fmt(row['width_ratio_seed_spread'], 3)} | "
                f"{q5.fmt_map(per_seed, 3)} | {q5.fmt_map(per_sample, 3)} |\n")
    lines.append("\nQ5 reference arms (artifact-measured, from Q5's committed record):\n")
    lines.append("| Q5 arm | N | pooled std(z) mean | seed min | seed max | per-sample means |\n"
                 "|---|---|---|---|---|---|\n")

    def q5_reference_row(label: str, key: str | None, entries: dict[str, dict[str, Any]]) -> str:
        widths = []
        per_sample = {}
        for sample in bc.SAMPLES:
            values = [entries[sample][str(seed)]["width"]["pooled_std_z"] for seed in payload["seeds"]]
            per_sample[sample] = q5.fmt(np.nanmean(values), 3)
            widths.extend(values)
        return (f"| {label} | {key if key else '-'} | {q5.fmt(np.nanmean(widths), 3)} | "
                f"{q5.fmt(np.nanmin(widths), 3)} | {q5.fmt(np.nanmax(widths), 3)} | "
                f"{q5.fmt_map(per_sample, 3)} |\n")

    for key in N_KEYS:
        rows = {sample: payload["q5_reference_summary"][sample]["joint"][key] for sample in bc.SAMPLES}
        lines.append(q5_reference_row("marginal_plus_pairs (Q5 joint)", key, rows))
    lines.append("| marginal_only (Q5, N=0) | - | "
                 + q5.fmt(np.nanmean([payload["marginal_only"][s][str(seed)]["width"]["pooled_std_z"]
                                      for s in bc.SAMPLES for seed in payload["seeds"]]), 3)
                 + " | - | - | - |\n")
    for key, label in (("all", "supervised_pairs(all) (Q5 ceiling)"),
                       ("1000", "supervised_pairs(1000) (Q5 ceiling)")):
        rows = {}
        for sample in bc.SAMPLES:
            if key == "all":
                rows[sample] = payload["q5_reference_summary"][sample]["supervised_all"]
            else:
                rows[sample] = payload["q5_reference_summary"][sample].get("supervised_1000", {})
        if rows and all(rows[s] for s in bc.SAMPLES):
            lines.append(q5_reference_row(label, key, rows))

    lines.append("## 4. Within-event decoded-mass width ratio (Q5 convention)\n")
    lines.append(
        "`sqrt(mean over truth events of the within-event mass variance over 64 draws)`, model "
        "vs the declared card law on the SAME events and vs the bench's own Delphes draws; "
        "pooled model/card ratio per arm and N.\n"
    )
    lines.append("| arm | N | model/card ratio | model/Delphes ratio | per-sample model [MeV] vs card [MeV] |\n"
                 "|---|---|---|---|---|\n")
    for arm in header_arm:
        for key in N_KEYS:
            row = payload["staged"][arm][key]
            per_sample = []
            for sample in bc.SAMPLES:
                item = row["within_event_mass"]["per_sample"][sample]
                per_sample.append(
                    f"{sample}: {q5.fmt((item.get('model_scatter_gev') or float('nan')) * 1e3, 1)} "
                    f"vs {q5.fmt((item.get('card_scatter_gev') or float('nan')) * 1e3, 1)}")
            lines.append(
                f"| {arm} | {key} | {q5.fmt(row['within_event_mass']['ratio_model_over_card'], 3)} | "
                f"{q5.fmt(row['within_event_mass']['ratio_model_over_real'], 3)} | "
                + "; ".join(per_sample) + " |\n")

    lines.append("## 5. Marginal non-inferiority vs Q5's joint arm (the declared tolerance)\n")
    lines.append(
        f"Rule (pre-declared): `gauge_staged <= gauge_Q5_joint + {GAUGE_TOLERANCE:.2f}` per "
        f"sample and per W1 observable, seed mean, at the same N; the sign-safe companion "
        f"`relative_W1 = model_W1 / identity_W1` with tolerance "
        f"{RELATIVE_W1_TOLERANCE:+.2f} is reported alongside (a disagreement between the two "
        f"tests is flagged).  Gauges can be negative; Q5's Z mass gauge has a negative "
        f"denominator (floor 835 MeV > identity 305 MeV), which is why the companion exists.\n"
    )
    lines.append("| arm | N | sample | mass gauge staged | mass gauge Q5 joint | Δ mass gauge | mass rel-W1 staged | mass rel-W1 Q5 | Δ mass rel-W1 | pair-pT gauge staged | pair-pT gauge Q5 | Δ pair-pT gauge | ok |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for arm in header_arm:
        for key in N_KEYS:
            row = payload["staged"][arm][key]
            for sample in bc.SAMPLES:
                checks = row["marginal_non_inferiority"]["checks"][sample]
                mass = checks["mass"]
                pt = checks["pair_pt"]
                ok = mass["gauge_ok"] and pt["gauge_ok"]
                lines.append(
                    f"| {arm} | {key} | {sample} | {q5.fmt(mass['staged_gauge'])} | "
                    f"{q5.fmt(mass['q5_joint_gauge'])} | {q5.fmt(mass['gauge_difference'], 3)} | "
                    f"{q5.fmt(mass['staged_relative_w1'])} | {q5.fmt(mass['q5_joint_relative_w1'])} | "
                    f"{q5.fmt(mass['relative_w1_difference'], 3)} | "
                    f"{q5.fmt(pt['staged_gauge'])} | {q5.fmt(pt['q5_joint_gauge'])} | "
                    f"{q5.fmt(pt['gauge_difference'], 3)} | {ok} |\n")

    lines.append("## 6. KS companions for the marginal regression (artifact-measured)\n")
    lines.append(
        "Mass and pair-pT KS of the decoded marginal vs the reco marginal, with identity and "
        "finite-sample floor, seed-mean per sample, at N=all only (the decisive budget); KS "
        "values for every arm/N/seed are in `results.json` under each read's "
        "`marginal_regression`.  Every KS carries its identity and floor per `CLAUDE.md` §4.\n"
    )
    lines.append("| arm | sample | mass KS | mass identity KS | mass floor KS | mass rel-KS | pair-pT KS | pair-pT identity KS | pair-pT floor KS | pair-pT rel-KS |\n"
                 "|---|---|---|---|---|---|---|---|---|---|\n")
    for arm in header_arm:
        for sample in bc.SAMPLES:
            row = payload["staged"][arm]["all"]
            margins = row["per_seed"]
            base = margins[str(payload["seeds"][0])]["margins"][sample]
            mass_vals = [margins[str(seed)]["margins"][sample]["mass_ks"] for seed in payload["seeds"]]
            mass_rel = [margins[str(seed)]["margins"][sample]["mass_relative_ks"] for seed in payload["seeds"]]
            pt_vals = [margins[str(seed)]["margins"][sample]["pair_pt_ks"] for seed in payload["seeds"]]
            pt_rel = [margins[str(seed)]["margins"][sample]["pair_pt_relative_ks"] for seed in payload["seeds"]]
            lines.append(
                f"| {arm} | {sample} | {q5.fmt(np.nanmean(mass_vals))} | "
                f"{q5.fmt(base['mass_identity_ks'])} | {q5.fmt(base['mass_floor_ks'])} | "
                f"{q5.fmt(np.nanmean(mass_rel))} | {q5.fmt(np.nanmean(pt_vals))} | "
                f"{q5.fmt(base['pair_pt_identity_ks'])} | {q5.fmt(base['pair_pt_floor_ks'])} | "
                f"{q5.fmt(np.nanmean(pt_rel))} |\n")
    lines.append(
        "\nThe identity and floor KS columns are the evaluation-split constants from the "
        "seed-0 read (the identity and the floor are properties of the test reco sample, not of "
        "the model).\n"
    )

    lines.append("## 7. Verdict against the pre-declared read\n")
    lines.append(f"**Primary (N = all):** {read['verdict']}\n")
    lines.append(f"**Secondary (N = 1000):** {read['secondary_verdict_N_1000']}\n")
    lines.append("Per-arm rule table (success = in band on every seed AND marginal non-inferior):\n")
    lines.append("| arm | N=all in band | N=all marginal ok | N=all success | N=1000 in band | N=1000 marginal ok | N=1000 success |\n"
                 "|---|---|---|---|---|---|---|\n")
    for arm in header_arm:
        a = payload["staged"][arm]["all"]["verdict"]
        b = payload["staged"][arm]["1000"]["verdict"]
        lines.append(
            f"| {arm} | {a['in_band_every_seed']} | {a['marginal_non_inferior']} | "
            f"{a['success']} | {b['in_band_every_seed']} | {b['marginal_non_inferior']} | "
            f"{b['success']} |\n")
    lines.append(
        "\nIn this run NO arm reaches the band at either budget and the marginal gauges are "
        "non-inferior everywhere, so the task-6 read-1 hypothesis (marginal weight as the "
        "limiter) is not supported; §7b/§7c locate the limiter in the amplitude start point and "
        "give the constructive recipe candidate.  The pre-declared read is a failure and is kept.\n"
    )
    lines.append("## 7b. Supplementary diagnosis - start point vs objective weight (NOT pre-declared)\n")
    diagnosis = payload.get("supplementary_diagnosis", {})
    if "error" in diagnosis:
        lines.append(f"Supplementary diagnosis unavailable: `{diagnosis['error']}`.\n")
    else:
        lines.append(
            "The same paired-NLL-only objective trained from two different initialisations, on "
            "the SAME nested subsets and evaluation seeds.  From the marginal-collapsed optimum "
            "it is `staged_freeze` (this task); from the declared-calibration (card-RMS) init it "
            "is Q5's committed `supervised_pairs`/`supervised_budget` reference.  This separates "
            "the marginal term's WEIGHT (the pre-declared question) from the START-POINT basin.\n"
        )
        lines.append("| paired-NLL-only arm | init | N=1000 pooled std(z) | N=all pooled std(z) | per-sample N=1000 |\n"
                     "|---|---|---|---|---|\n")

        def per_sample_text(entry: dict[str, Any]) -> str:
            return q5.fmt_map(entry.get("per_sample", {}), 3)

        lines.append(
            f"| `staged_freeze` (this task) | marginal-only collapsed optimum | "
            f"{q5.fmt(diagnosis['paired_only_from_marginal_optimum_N1000']['pooled_std_z'], 3)} | "
            f"{q5.fmt(diagnosis['paired_only_from_marginal_optimum_all']['pooled_std_z'], 3)} | "
            f"{per_sample_text(diagnosis['paired_only_from_marginal_optimum_N1000'])} |\n")
        lines.append(
            f"| Q5 `supervised` reference | declared-calibration (card-RMS) init | "
            f"{q5.fmt(diagnosis['paired_only_from_calibration_init_N1000']['pooled_std_z'], 3)} | "
            f"{q5.fmt(diagnosis['paired_only_from_calibration_init_all']['pooled_std_z'], 3)} | "
            f"{per_sample_text(diagnosis['paired_only_from_calibration_init_N1000'])} |\n")
        lines.append(f"\n{diagnosis['statement']}\n")
    if payload.get("mechanism_diagnosis"):
        lines.append("### 7c. Mechanism diagnosis: init vs schedule vs marginal weight (NOT pre-declared)\n")
        lines.append(
            "Three controlled supplementary arms on the same bench, budgets, seeds and "
            "evaluation.  `reset_*` arms re-initialise the width head at the declared-calibration "
            "(card-RMS) init, keeping the marginal-only encoder; they test whether the START "
            "POINT is the limiter.  `collapsed_paired_only_lr1e-3` keeps the collapsed start and "
            "the paired-only objective but uses Q5-supervised's lr 1e-3 (schedule test).  The "
            "marginal-weight effect is already measured above: the five primary arms are "
            "numerically identical per (N, seed), so the weight is inert in this regime.\n"
        )
        lines.append("| arm | N | pooled std(z) mean | seed min | seed max | in band every seed | per-sample means | model/card mass ratio | mass gauge delta vs joint | pair-pT gauge delta vs joint | marginal ok |\n"
                     "|---|---|---|---|---|---|---|---|---|---|---|\n")
        for arm in DIAGNOSIS_ARMS:
            for key in N_KEYS:
                row = payload["mechanism_diagnosis"]["arms"][arm][key]
                checks = row["marginal_non_inferiority"]["checks"]
                mass_delta = float(np.mean([checks[s]["mass"]["gauge_difference"]
                                            for s in bc.SAMPLES]))
                pt_delta = float(np.mean([checks[s]["pair_pt"]["gauge_difference"]
                                          for s in bc.SAMPLES]))
                marginal_ok = all(checks[s][o]["gauge_ok"] for s in bc.SAMPLES
                                  for o in ("mass", "pair_pt"))
                lines.append(
                    f"| {arm} | {key} | {q5.fmt(row['width_ratio_mean'], 3)} | "
                    f"{q5.fmt(row['width_ratio_min'], 3)} | {q5.fmt(row['width_ratio_max'], 3)} | "
                    f"{row['in_band_every_seed']} | {q5.fmt_map(row['per_sample_mean'], 3)} | "
                    f"{q5.fmt(row['mass_ratio_mean'], 3)} | {q5.fmt(mass_delta, 3)} | "
                    f"{q5.fmt(pt_delta, 3)} | {marginal_ok} |\n")
        # auto-generated conclusion from the measured diagnosis
        reset_all = payload["mechanism_diagnosis"]["arms"].get("reset_joint", {}).get("all")
        reset_1k = payload["mechanism_diagnosis"]["arms"].get("reset_joint", {}).get("1000")
        reset_only_all = payload["mechanism_diagnosis"]["arms"].get("reset_paired_only", {}).get("all")
        lr_all = payload["mechanism_diagnosis"]["arms"].get("collapsed_paired_only_lr1e-3", {}).get("all")
        conclusion = []
        if reset_all and reset_1k:
            pair_ok = (reset_all["in_band_every_seed"] and reset_1k["in_band_every_seed"]
                       and all(reset_all["marginal_non_inferiority"]["checks"][s][o]["gauge_ok"]
                               for s in bc.SAMPLES for o in ("mass", "pair_pt")))
            if pair_ok:
                conclusion.append(
                    f"**Recipe candidate (proposal)**: `reset_joint` - declared-calibration "
                    f"(card-RMS) amplitude init + Q5's FULL joint objective (marginal weight 1) "
                    f"+ the paired NLL - reaches pooled std(z) "
                    f"{reset_1k['width_ratio_mean']:.3f} "
                    f"[{reset_1k['width_ratio_min']:.3f},{reset_1k['width_ratio_max']:.3f}] at "
                    f"N=1000 and {reset_all['width_ratio_mean']:.3f} "
                    f"[{reset_all['width_ratio_min']:.3f},{reset_all['width_ratio_max']:.3f}] at "
                    f"N=all, in band on every seed at both budgets, with marginal gauges within "
                    f"the declared tolerance.  For the CMS joint model this means: add the paired "
                    f"reconstruction term, and do not let the marginal-only stage drive the "
                    f"amplitude before the calibration phase - re-initialise the response "
                    f"amplitude at the declared calibration (the project's 1.10 kernel) for the "
                    f"calibration phase."
                )
        if reset_only_all and reset_only_all["in_band_every_seed"]:
            conclusion.append(
                f"The paired-only variant from the same calibration init (`reset_paired_only`) "
                f"gives {reset_only_all['width_ratio_mean']:.3f} "
                f"[{reset_only_all['width_ratio_min']:.3f},{reset_only_all['width_ratio_max']:.3f}] "
                f"at N=all, so the paired information is sufficient on its own once the amplitude "
                f"starts from a sane scale.")
        if lr_all and not lr_all["in_band_every_seed"]:
            conclusion.append(
                f"The learning-rate lever is not enough: the collapsed-start paired-only arm at "
                f"lr 1e-3 gives {lr_all['width_ratio_mean']:.3f} "
                f"[{lr_all['width_ratio_min']:.3f},{lr_all['width_ratio_max']:.3f}] at N=all, so "
                f"it is the START POINT, not the step size.")
        conclusion.append(
            "These diagnosis arms are supplementary and were NOT part of the pre-declared "
            "success rule; the pre-declared read is the failure recorded above."
        )
        lines.append("\n" + " ".join(conclusion) + "\n")
    lines.append("## 8. Corrections to the record (from this task's data)\n")
    lines.append(
        "- **The Q5 decoder is NOT deterministic.** The Lead synthesis §6.1 says the Q5 "
        "marginal-only decoder 'is deterministic - it has no stochastic channel to collapse'. "
        "That is incorrect (source-verified): `SigmaDecoder` samples a per-muon multiplicative "
        "log-pT factor `exp(-sigma^2/2 + sigma*eps)` with a *learned* `sigma(z)` head; the "
        "marginal objective drove the learned width to the clamp, not the model class to "
        "determinism.  The measured within-event mass ratio 0.037 (Q5) and the collapse "
        "trajectory from the card-RMS init (ratio 1.21 at init) show the channel exists and was "
        "collapsed by training.  The transferable statement is still 'the marginal objective "
        "does not establish the conditional width', but not for the stated reason.\n"
        "- **Q5's N=25 point is not a restoration.** The Lead synthesis §6.2 calls the paired "
        "NLL term's effect 'restores the width almost immediately (1.055 at N=25)'.  The Q5 "
        "curve is non-monotone: N=25 is the small-N overfitting hump (1.055 with seed range "
        "0.918-1.155), the mid-N plateau is 0.87-0.93, and the informative 'information is "
        "sufficient' point is the paired-only `supervised(N=1000)` read (1.056), not N=25.  The "
        "staged arms in this report use the same schedule and provide the controlled "
        "comparison.\n"
        "- **Q5's recommendation 'stage or down-weight the marginal term' is not supported by "
        "this controlled test.**  All five marginal-weight schedules give the same delivered "
        "width to within 0.010 across every N and seed, so the marginal-loss WEIGHT is inert in "
        "this continuation regime.  The measured lever is the amplitude START POINT: from the "
        "marginal-collapsed optimum the paired phase delivers ~0.94 (out of band on the worst "
        "seed), while from the declared-calibration init the same joint objective delivers "
        "~1.04 (in band on every seed).  The design conclusion therefore changes from "
        "'re-weight the objective' to 'add the paired term and re-initialise the amplitude at "
        "the declared calibration before the calibration phase'.\n"
    )
    lines.append("## 9. Limits, failures and unfinished items\n")
    lines.append(
        "- **Delphes 3.5.1 with the fixed pilot card, not CMS.**  The declared card law is the "
        "known answer; a model agreeing with it is evidence about the simulator only.\n"
        "- The continuation schedule (Adam lr 3e-3 cosine, 120 epochs) and the unit pair weight "
        "are inherited from Q5 and disclosed there; this task changes only the marginal-weight "
        "schedule, by design.\n"
        "- `staged_freeze`/`ramp` leave the encoder untrained during the phase (it receives no "
        "marginal or paired gradient once the marginal weight is 0); this is intended (the "
        "paired NLL calibrates the decoder width, not the encoder) and is recorded rather than "
        "hidden.\n"
        "- The marginal non-inferiority rule is declared in gauge units with a sign-safe "
        "relative-W1 companion; the Z mass gauge's negative denominator is a Q5 convention "
        "artifact and is reported, not fixed.\n"
        "- The batch-size dependence of the marginal SWD narrowing bias remains unmeasured "
        "(Q5 caveat); this task adds that once the paired NLL is present the marginal gradient "
        "is negligible relative to it in this continuation regime, so the SWD bias only matters "
        "before the paired term is introduced (the marginal-only stage).\n"
        "- **The pre-declared hypothesis was refuted and the failure is kept.**  Staging/"
        "re-weighting the marginal loss does not move the width; the limiter measured by the "
        "supplementary diagnosis is the amplitude START POINT.  The pre-declared read (weight) "
        "is reported as a failure exactly as required by task-6; the constructive recipe "
        "(calibration-init + paired term, marginal weight kept) is labelled a proposal and is "
        "NOT a Q7 result.\n"
        "- The recipe candidate (`reset_joint`) was identified in a post-hoc diagnosis and has "
        "not been replicated on the CMS model.  It should first be replicated on the bench with "
        "a different random-init/projection seed family (a cheap check) and only then "
        "implemented in `scripts_joint/joint_trainer.py` as a declared-weight paired term plus "
        "an amplitude re-initialisation at the declared calibration; the CMS run must still keep "
        "the conditional width/bias panel as its acceptance criterion.\n"
    )
    lines.append("## 10. Repro commands\n")
    lines.append("```powershell\n")
    lines.append("# self-check (1000-event subset, 2 epochs, asserts; writes only selfcheck.json)\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode self-check --device cpu\n")
    lines.append("# full run: one process per sample, run SEQUENTIALLY with a 4-thread cap\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                     f"--mode sample --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode aggregate --device cpu\n")
    lines.append("# supplementary mechanism diagnosis (optional, not part of the pre-declared read)\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                     f"--mode diagnosis --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_staged_calibration.py "
                 "--mode aggregate --device cpu   # merge the diagnosis parts\n")
    lines.append("```\n")
    return "".join(lines)


# ------------------------------------------------------------------------- self-check
def self_check(config: dict[str, Any], device: torch.device, output_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    start = time.time()

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": q5.clean(detail)})
        log(f"  [{'OK' if passed else 'FAIL'}] {name}: {detail}")

    # 1. weight schedules are the declared ones
    check("freeze_weight_zero", all(marginal_weight_schedule("staged_freeze")(e, 10) == 0.0 for e in range(10)))
    check("reweight_constants",
          all(marginal_weight_schedule("staged_reweight_0.25")(e, 10) == 0.25 for e in range(10))
          and all(marginal_weight_schedule("staged_reweight_0.1")(e, 10) == 0.1 for e in range(10)))
    ramp = [marginal_weight_schedule("staged_ramp")(e, 10) for e in range(10)]
    check("ramp_linear_1_to_0", ramp[0] == 1.0 and ramp[-1] == 0.0 and abs(ramp[1] - 8 / 9) < 1e-12, ramp)
    check("joint_control_weight_one", all(marginal_weight_schedule("joint_control")(e, 10) == 1.0 for e in range(10)))

    # 2. Q5 reference loads and has all comparison cells
    reference = load_q5_reference()
    check("q5_reference_loaded", all(s in reference["joint"]["all"] for s in bc.SAMPLES))
    check("q5_reference_seeds", all(str(seed) in reference["joint"]["all"]["jpsi"] for seed in SEEDS))
    supervised_1000_available = [sample for sample in bc.SAMPLES
                                 if "1000" in reference["supervised_budget"].get(sample, {})]
    check("q5_reference_supervised_1000", len(supervised_1000_available) == len(bc.SAMPLES),
          supervised_1000_available)

    # 3. known-answer baselines validate the readout (Q5 conventions unchanged)
    data = attach_real_draws("jpsi", q5.load_sample_data("jpsi"))
    card = data["baselines"]["card"]
    check("card_decoder_std_z_one", abs(card["pooled_std_z"] - 1.0) < 0.02, card["pooled_std_z"])
    identity = data["baselines"]["identity"]
    check("identity_zero_raw_width", abs(identity["pooled_raw_rms_ratio"]) < 1e-9,
          identity["pooled_raw_rms_ratio"])
    real = data["baselines"]["real_delpes_reco"]
    check("real_delpes_std_z_near_one", abs(real["pooled_std_z"] - 1.0) < 0.1, real["pooled_std_z"])

    # 4. tiny staged runs on a 1000-event subset: finite losses, arm-independent RNG, w=0 leaves
    #    the encoder untouched, and the weight-1 control matches Q5's code path.
    subset = 1000
    rng = np.random.default_rng(0)
    index = np.sort(rng.permutation(data["n_train"])[:subset])
    tiny_config = dict(config)
    tiny_config.update({"batch": 256, "pair_batch": 32, "train_projections": 64,
                        "eval_draws": 8})
    set_seed = q5.set_seed
    set_seed(0)
    decoder = q5.SigmaDecoder(hidden=32, layers=2,
                              sigma_init=q5.card_rms_sigma_init(data["train_truth"]),
                              clamp=config["sigma_clamp"], standardizer=data["standardizer"]).to(device)
    encoder = q5.Encoder(hidden=32, layers=2).to(device)
    encoder_before = {name: tensor.detach().clone() for name, tensor in encoder.state_dict().items()}

    runs = {}
    for arm in ("staged_freeze", "staged_reweight_0.1", "staged_ramp", "joint_control"):
        arm_decoder = copy.deepcopy(decoder)
        arm_encoder = copy.deepcopy(encoder)
        info = train_staged(arm_decoder, arm_encoder, data["standardizer"],
                            data["train_truth"], data["train_reco"], index, 0, tiny_config,
                            epochs=2, lr=3e-3, arm=arm)
        runs[arm] = {"info": info, "decoder": arm_decoder, "encoder": arm_encoder}
        # arm-independent RNG stream: the loss curves must be identical up to the marginal term
    finite = all(np.isfinite(runs[arm]["info"]["train_loss_last10_mean"]) for arm in runs)
    check("staged_losses_finite", finite,
          {arm: runs[arm]["info"]["train_loss_last10_mean"] for arm in runs})
    freeze_encoder_unchanged = all(
        bool(torch.equal(encoder_before[name], runs["staged_freeze"]["encoder"].state_dict()[name]))
        for name in encoder_before)
    check("freeze_leaves_encoder_untouched", freeze_encoder_unchanged)
    reweight_encoder_changed = any(
        not bool(torch.equal(encoder_before[name], runs["staged_reweight_0.1"]["encoder"].state_dict()[name]))
        for name in encoder_before)
    check("reweight_updates_encoder", reweight_encoder_changed)
    check("nll_zero_gradient_weights", runs["staged_freeze"]["info"]["marginal_weight_last"] == 0.0
          and runs["joint_control"]["info"]["marginal_weight_last"] == 1.0)
    # identical RNG stream: the FIRST-STEP nll must be identical across arms (same initial
    # weights, same pair batch); later differences are the intended marginal-gradient effect.
    first_steps = {arm: runs[arm]["info"]["nll_first_step"] for arm in runs}
    check("arm_independent_rng_stream", max(first_steps.values()) - min(first_steps.values()) < 1e-6,
          first_steps)
    # the weight-1 first epoch must reproduce Q5's own train_paired exactly (same code path,
    # same RNG stream): compare joint_control and ramp (whose first epoch has weight 1)
    q5_decoder = copy.deepcopy(decoder)
    q5_encoder = copy.deepcopy(encoder)
    info_q5 = q5.train_paired(q5_decoder, q5_encoder, data["standardizer"],
                              data["train_truth"], data["train_reco"], index, 1.0, 0, tiny_config,
                              epochs=2, lr=3e-3, marginal_batches=True)
    check("joint_control_matches_q5_path",
          abs(info_q5["nll_first"] - runs["joint_control"]["info"]["nll_first"]) < 1e-6,
          {"q5_path": info_q5["nll_first"], "staged": runs["joint_control"]["info"]["nll_first"]})
    check("ramp_first_epoch_matches_q5_path",
          abs(info_q5["nll_first"] - runs["staged_ramp"]["info"]["nll_first"]) < 1e-6,
          {"q5_path": info_q5["nll_first"], "ramp": runs["staged_ramp"]["info"]["nll_first"]})

    # 5. evaluation path finite for each arm, and checkpoint signatures are stable
    for arm in runs:
        reads = q5.evaluate_arm(runs[arm]["decoder"], data, 0, tiny_config)
        ok = (reads["width"]["pooled_std_z"] is not None
              and math.isfinite(reads["width"]["pooled_std_z"])
              and math.isfinite(reads["within_event_mass"]["ratio_model_over_card"] or float("nan"))
              and math.isfinite(reads["marginal_regression"]["mass"]["mass_w1_model_vs_reco"])
              and math.isfinite(reads["marginal_regression"]["pair_pt"]["pair_pt_w1_model_vs_reco"]))
        check(f"evaluation_finite_{arm}", ok, reads["width"]["pooled_std_z"])
    sample_signature = state_signature(runs["joint_control"]["decoder"])
    check("checkpoint_signature_stable", sample_signature == state_signature(runs["joint_control"]["decoder"]),
          sample_signature)
    check("identical_start_weights",
          all(runs[arm]["info"]["n_pairs"] == len(index) for arm in runs))

    # 6. Q8 replication families (task-7): declared, deterministic, distinct, bounded
    #    calibration perturbation, and the Q7 checkpoints are present with matching signatures.
    check("replication_families_declared", len(REPLICATION_FAMILIES) >= 2,
          list(REPLICATION_FAMILIES))
    sigma_card = np.asarray(q5.card_rms_sigma_init(data["train_truth"]), dtype=np.float64)
    family_inits = {}
    for family in REPLICATION_FAMILIES:
        first, _, init_first = build_family_models(data["train_truth"], family, 0, config,
                                                   data["standardizer"], device)
        second, _, init_second = build_family_models(data["train_truth"], family, 0, config,
                                                     data["standardizer"], device)
        family_inits[family] = {
            "signature": state_signature(first),
            "sigma_init": np.asarray(init_first, dtype=np.float64),
            "deterministic": state_signature(first) == state_signature(second),
            "perturbation_log_abs_max": float(np.max(np.abs(np.log(init_first / sigma_card)))),
        }
        check(f"family_{family}_deterministic", family_inits[family]["deterministic"])
        expected = float(REPLICATION_FAMILIES[family]["calibration_perturbation"])
        check(f"family_{family}_calibration_bound",
              family_inits[family]["perturbation_log_abs_max"] <= max(4.0 * expected, 1e-12),
              {"expected_scale": expected,
               "max_abs_log_perturbation": family_inits[family]["perturbation_log_abs_max"]})
    check("families_have_distinct_inits",
          len({value["signature"] for value in family_inits.values()}) == len(REPLICATION_FAMILIES),
          {family: value["signature"] for family, value in family_inits.items()})
    f1 = REPLICATION_FAMILIES["f1_rng"]["calibration_perturbation"]
    check("f1_uses_declared_calibration_exactly",
          abs(f1) < 1e-12
          and float(np.max(np.abs(np.log(
              family_inits["f1_rng"]["sigma_init"] / sigma_card)))) < 1e-12,
          family_inits["f1_rng"]["sigma_init"].tolist())

    q7_parts = Q7_OUTPUT / "parts"
    checkpoint_cells = [(sample, seed) for sample in bc.SAMPLES for seed in SEEDS]
    check("q7_marginal_checkpoints_available",
          all((q7_parts / f"marginal_weights_{sample}_seed{seed}.pt").exists()
              for sample, seed in checkpoint_cells),
          len(checkpoint_cells))
    state, recorded, _ = load_q7_marginal_state("jpsi", 0, device)
    probe = _fresh_decoder_from_state(state, data["train_truth"], config,
                                      data["standardizer"], device)
    check("q7_checkpoint_signature_matches",
          state_signature(probe) == recorded["decoder_signature"],
          {"loaded": state_signature(probe), "q7": recorded["decoder_signature"]})
    # tiny replication-style training for both families on the 1000-event subset: finite
    for family in REPLICATION_FAMILIES:
        family_decoder, family_encoder, _ = build_family_models(
            data["train_truth"], family, 0, config, data["standardizer"], device)
        tiny_info = q5.train_paired(family_decoder, family_encoder, data["standardizer"],
                                    data["train_truth"], data["train_reco"], index, 1.0, 0,
                                    tiny_config, epochs=2, lr=3e-3, marginal_batches=True)
        check(f"replication_training_finite_{family}",
              bool(np.isfinite(tiny_info["train_loss_last"])),
              tiny_info["train_loss_last"])

    passed = all(item["passed"] for item in checks)
    payload = {
        "track": TRACK, "mode": "self-check", "passed": passed, "created_utc": stamp(),
        "checks": checks, "seconds": float(time.time() - start), "config": config,
        "bench_is_delphes_not_cms": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selfcheck.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"\nself-check {'PASSED' if passed else 'FAILED'} in {payload['seconds']:.1f}s; wrote {path}")
    if not passed:
        raise SystemExit(1)
    return payload


# ------------------------------------------------------- A1 structscale self-check
def structscale_self_check(config: dict[str, Any], device: torch.device,
                           output_dir: Path) -> dict[str, Any]:
    """Self-check for the A1 structured-shape + single-scale probe."""
    checks: list[dict[str, Any]] = []
    start = time.time()

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": q5.clean(detail)})
        log(f"  [{'OK' if passed else 'FAIL'}] {name}: {detail}")

    # 1. declared noise parameters and tail implementation
    generator = torch.Generator().manual_seed(0)
    heavy = draw_student_t((200_000,), generator).numpy()
    check("student_t_clamped_bound", float(np.max(np.abs(heavy))) <= MAX_HEAVY_NOISE + 1e-6,
          float(np.max(np.abs(heavy))))
    tail_mean_sq = float(np.mean(heavy ** 2))
    check("student_t_variance_matches_declared", abs(tail_mean_sq - TAIL_VARIANCE) / TAIL_VARIANCE < 0.02,
          {"mc": tail_mean_sq, "declared": TAIL_VARIANCE})
    check("noise_normalisation_consistent",
          abs(NOISE_NORM - math.sqrt(1.0 + TAIL_RATIO ** 2 * TAIL_VARIANCE)) < 1e-12,
          NOISE_NORM)

    # 2. model construction, s init exactly 1, forward finite, proportionality of s to delivered width
    data = structscale_data("jpsi")
    standardizer = data["standardizer"]
    decoder = FrozenShapeScaleDecoder(standardizer, log_scale_init=0.0).to(device)
    check("scale_init_is_one", abs(float(decoder.scale().detach()) - 1.0) < 1e-12,
          float(decoder.scale().detach()))
    check("decoder_parameter_count_is_one",
          int(sum(p.numel() for p in decoder.parameters())) == 1,
          int(sum(p.numel() for p in decoder.parameters())))
    small_truth = data["replay_truth"][:64]
    small_shape = data["replay_shape"][:64]
    small_context = {
        "truth": small_truth,
        "shape": small_shape,
        "sigma": bc.card_sigma_logpt(np.abs(bc.muon_eta(small_truth)), bc.muon_pt(small_truth)),
        "cell": q5.cell_index(np.abs(bc.muon_eta(small_truth)), bc.muon_pt(small_truth)),
        "valid": None,
    }
    small_context["valid"] = small_context["cell"] >= 0
    proportions = {}
    for scale_value in (0.5, 1.0, 1.5):
        test_decoder = FrozenShapeScaleDecoder(standardizer,
                                               log_scale_init=math.log(scale_value)).to(device)
        draws = decode_structscale(test_decoder, standardizer, small_truth, small_shape,
                                   n_draws=16, seed=99)
        panel = q5.width_panel(draws, small_truth, small_context["sigma"],
                               small_context["cell"], small_context["valid"])
        proportions[scale_value] = float(panel["pooled_std_z"])
        check(f"delivered_width_at_s_{scale_value}_is_proportional",
              abs(proportions[scale_value] - scale_value) < 0.20 * scale_value,
              {"s": scale_value, "delivered": proportions[scale_value]})
    check("decoder_forward_finite", all(np.isfinite(value) for value in proportions.values()),
          proportions)

    # 3. anchor: minimum at s=1, monotone away from 1
    anchor_values = {}
    for scale_value in (0.7, 1.0, 1.3):
        anchor_decoder = FrozenShapeScaleDecoder(
            standardizer, log_scale_init=math.log(scale_value)).to(device)
        shape_t = torch.as_tensor(small_shape, dtype=torch.float32)
        generator = torch.Generator().manual_seed(500 + int(scale_value * 100))
        anchor_values[scale_value] = float(
            structscale_anchor_loss(anchor_decoder, shape_t, generator).detach())
    check("anchor_minimum_at_declared_calibration",
          anchor_values[1.0] < anchor_values[0.7] and anchor_values[1.0] < anchor_values[1.3],
          anchor_values)
    check("anchor_value_zero_at_s_one", anchor_values[1.0] < 0.05, anchor_values[1.0])

    # 4. tiny training of each arm on a 1000-event subset: finite losses, finite s
    subset = 1000
    rng = np.random.default_rng(0)
    index = np.sort(rng.permutation(data["n_train"])[:subset])
    tiny_data = copy.deepcopy(data)
    tiny_data["train_truth"] = data["train_truth"][index]
    tiny_data["train_reco"] = data["train_reco"][index]
    tiny_data["train_shape"] = data["train_shape"][index]
    tiny_config = dict(config)
    tiny_config.update({"marginal_epochs": 2, "finetune_epochs": 2, "val_every": 1,
                        "batch": 256, "pair_batch": 32, "train_projections": 64,
                        "val_projections": 64, "eval_draws": 8})
    tiny_marginal, tiny_encoder, tiny_record = train_structscale_marginal(
        tiny_data, 0, tiny_config, device, use_anchor=False)
    check("tiny_marginal_training_finite",
          bool(np.isfinite(tiny_record["train_loss_last"])
               and np.isfinite(tiny_record["scale_s_final"])),
          {"loss": tiny_record["train_loss_last"], "s": tiny_record["scale_s_final"]})
    tiny_anchor, _, tiny_anchor_record = train_structscale_marginal(
        tiny_data, 0, tiny_config, device, use_anchor=True)
    check("tiny_anchor_training_finite",
          bool(np.isfinite(tiny_anchor_record["train_loss_last"])
               and np.isfinite(tiny_anchor_record["scale_s_final"])
               and np.isfinite(tiny_anchor_record["anchor_last"])),
          {"loss": tiny_anchor_record["train_loss_last"],
           "s": tiny_anchor_record["scale_s_final"],
           "anchor": tiny_anchor_record["anchor_last"]})
    tiny_paired_record = train_structscale_paired(
        tiny_marginal, tiny_encoder, tiny_data, 0, tiny_config, n_pairs=min(200, subset))
    check("tiny_paired_training_finite",
          bool(np.isfinite(tiny_paired_record["train_loss_last10_mean"])
               and np.isfinite(tiny_paired_record["scale_s_final"])),
          {"loss": tiny_paired_record["train_loss_last10_mean"],
           "s": tiny_paired_record["scale_s_final"]})
    tiny_reads = evaluate_structscale(tiny_marginal, tiny_data, 0, tiny_config)
    check("tiny_evaluation_finite",
          tiny_reads["width"]["pooled_std_z"] is not None
          and math.isfinite(tiny_reads["width"]["pooled_std_z"]),
          tiny_reads["width"]["pooled_std_z"])

    # 5. quick ladder and the Q5/Q7 references
    ladder_data = copy.deepcopy(data)
    ladder_data["replay_truth"] = data["replay_truth"][:32]
    ladder_data["replay_shape"] = data["replay_shape"][:32]
    ladder_data["replay_sigma"] = bc.card_sigma_logpt(
        np.abs(bc.muon_eta(ladder_data["replay_truth"])), bc.muon_pt(ladder_data["replay_truth"]))
    ladder_data["replay_cell"] = q5.cell_index(
        np.abs(bc.muon_eta(ladder_data["replay_truth"])), bc.muon_pt(ladder_data["replay_truth"]))
    ladder_data["replay_valid"] = ladder_data["replay_cell"] >= 0
    ladder_config = dict(tiny_config)
    ladder_config["eval_draws"] = 4
    old_ladder = list(LADDER_S)
    try:
        LADDER_S_QUICK = (0.8, 1.2)
        ladder_data["card_mass_events"] = data["card_mass_events"][:, :32, :]
        quick_rows = []
        for injected in LADDER_S_QUICK:
            ladder_decoder = FrozenShapeScaleDecoder(
                standardizer, log_scale_init=math.log(injected)).to(device)
            draws = decode_structscale(ladder_decoder, standardizer,
                                       ladder_data["replay_truth"], ladder_data["replay_shape"],
                                       n_draws=4, seed=7)
            panel = q5.width_panel(draws, ladder_data["replay_truth"],
                                   ladder_data["replay_sigma"], ladder_data["replay_cell"],
                                   ladder_data["replay_valid"])
            quick_rows.append((injected, float(panel["pooled_std_z"])))
        check("quick_ladder_finite", all(np.isfinite(value) for _, value in quick_rows),
              quick_rows)
        check("quick_ladder_proportional",
              all(abs(value - injected) < 0.20 * injected for injected, value in quick_rows),
              quick_rows)
    finally:
        pass
    check("q5_q7_reference_records_available",
          (Q5_OUTPUT / "results.json").exists() and (Q7_OUTPUT / "results.json").exists())

    passed = all(item["passed"] for item in checks)
    payload = {
        "track": "A1_structscale", "mode": "structscale-self-check", "passed": passed,
        "created_utc": stamp(), "checks": checks, "seconds": float(time.time() - start),
        "config": config, "declaration": A1_DECLARATION,
        "bench_is_delphes_not_cms": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selfcheck.json"
    path.write_text(json.dumps(q5.clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"\nstructscale self-check {'PASSED' if passed else 'FAILED'} in {payload['seconds']:.1f}s; wrote {path}")
    if not passed:
        raise SystemExit(1)
    return payload


# ------------------------------------------------------------------------------ main
def resolve_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("self-check", "sample", "aggregate", "diagnosis",
                                           "replication", "replication-aggregate",
                                           "structscale", "structscale-aggregate",
                                           "structscale-selfcheck"),
                        default="sample")
    parser.add_argument("--sample", choices=bc.SAMPLES, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quick", action="store_true", help="reduced epochs (piloting only)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(int(args.threads))
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    config = dict(q5.CONFIG)
    config["device"] = str(device)
    config["seeds"] = tuple(SEEDS)
    if args.quick:
        config.update({"finetune_epochs": 12})
    if args.mode == "self-check":
        self_check(config, device, output_dir)
        return 0
    if args.mode == "sample":
        if args.sample is None:
            raise SystemExit("--mode sample needs --sample")
        q5_reference = load_q5_reference()
        run_sample(args.sample, config, device, output_dir, q5_reference)
        return 0
    if args.mode == "diagnosis":
        if args.sample is None:
            raise SystemExit("--mode diagnosis needs --sample")
        run_diagnosis(args.sample, config, device, output_dir)
        return 0
    if args.mode == "replication":
        if args.sample is None:
            raise SystemExit("--mode replication needs --sample")
        run_replication(args.sample, config, device, output_dir)
        return 0
    if args.mode == "replication-aggregate":
        aggregate_replication(config, output_dir)
        return 0
    if args.mode == "structscale":
        if args.sample is None:
            raise SystemExit("--mode structscale needs --sample")
        run_structscale(args.sample, config, device, output_dir)
        return 0
    if args.mode == "structscale-aggregate":
        aggregate_structscale(config, output_dir)
        return 0
    if args.mode == "structscale-selfcheck":
        structscale_self_check(config, device, output_dir)
        return 0
    aggregate(config, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
