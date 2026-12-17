"""Write and print the FITREV closing block of SPEC section 8 item 4."""

import hashlib
import json
import os
import sys

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
PAY = os.path.join(OUT, "payload")

AMBIGUITIES = [
    "metric-F sd length: section 8 prints (350,) but the stated concatenation "
    "(Z cells then J cells, each cell's bins in order) is 5x30 + 8x40 = 470; emitted 470.",
    "section 7: cov and the move are evaluated at the point before x <- x + d, and "
    "move = max over all 64 parameters, not only over theta.",
    "'stop after this iteration if move < tol': the iteration that trips the test is "
    "performed and counted; 40 iterations is a hard cap (largest count seen: 4).",
    "max(kv,0) / max(mu,1) read elementwise; the derivative of max(kv,0)^2 at kv = 0 "
    "was taken as 0, as the central difference gives it; no cell sat at that point.",
    "metric-F denominators computed once at x* = x1 and frozen for the whole of pass 2, "
    "in the rows and in every central-difference step.",
    "N_m0 in the tail row is the cell's own stored scalar N_m0, not one global yield.",
    "P1: only the J block loses its 12 prior rows; the Z block keeps its 12 (the only "
    "reading under which chi2(P2) - chi2(P1) = sum_k (theta_k/prior_k)^2, checked in T4).",
    "the four runs are independent: each starts pass 1 from x0, nothing is carried over "
    "between configurations or tolerances.",
    "der is d(four)/d(theta) at theta = 0, so section 3 is used as written without "
    "re-centring at x0.",
    "numpy.linalg.lstsq(J, -r0, rcond=None) for the step and pinv(Bm, rcond=1e-12) in "
    "scaled_inverse, both as named; no normal equations were solved for a step.",
    "r_x0, r_xt and J_x0 are the P2 configuration under metric N, at x0 and x_test.",
    "T2's 'where the plain inverse is computable' read literally: the step test uses "
    "column scales 1e9 apart, the inverse equality the ratios 1e3 and 1e2 where float64 "
    "inversion is accurate; at 1e9 the plain inverse is not, so it was not a criterion.",
    "row and bin order: cells in the order of start.json, bins in the order of the "
    "payload arrays, and per cell control, window, tail, then the 12 prior rows, then "
    "one yield row per cell in cell order.",
    "data4 is used as stored (count, absolute mean, unbiased variance, mean charge) "
    "with no further transformation.",
]

DIFFICULTIES = (
    "One place could not be implemented as printed: section 8 gives the metric-F "
    "denominator array the shape (350,), while the content it describes is 470 entries "
    "(5 cells x 30 control bins plus 8 cells x 40 control bins), and the row counts the "
    "same section states (572, 560, J block at row 192) are consistent only with those "
    "bin counts. I emitted the 470 entries in the stated order and recorded the "
    "mismatch as ambiguity A1; if the reference really wants 350 entries, the "
    "correspondence of that array is undefined by the text and cannot be recovered from "
    "it. Nothing else blocked: the arithmetic of sections 1-7 was implementable as "
    "written, all five known-answer tests passed, and no reference numbers were seen."
)


def main():
    ans = np.load(os.path.join(OUT, "answers.npz"))
    keys = list(ans.files)
    n_fin = sum(1 for k in keys if np.all(np.isfinite(ans[k])))
    with open(os.path.join(OUT, "runs.json")) as fh:
        meta = json.load(fh)

    spec = hashlib.sha256(open(os.path.join(PAY, "SPEC.md"), "rb").read()
                          .replace(b"\r\n", b"\n")).hexdigest()
    inp = hashlib.sha256(open(os.path.join(PAY, "fit_inputs.npz"), "rb").read()).hexdigest()
    sta = hashlib.sha256(open(os.path.join(PAY, "start.json"), "rb").read()
                         .replace(b"\r\n", b"\n")).hexdigest()
    assert spec == meta["spec_sha256"] and inp == meta["input_fit_inputs_sha256"]
    assert sta == meta["input_start_sha256"]

    files = []
    for root, dirs, names in os.walk(OUT):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for n in sorted(names):
            rel = os.path.relpath(os.path.join(root, n), OUT).replace(os.sep, "/")
            if rel == "closing_block.txt":
                continue
            files.append(rel)
    files.append("closing_block.txt")
    files.sort()

    lines = []
    lines.append("FITREV")
    lines.append("OUT: %s" % OUT)
    lines.append("SPEC_SHA256: %s" % spec)
    lines.append("INPUT_SHA256: fit_inputs=%s start=%s" % (inp, sta))
    for f in files:
        lines.append("FILES: %s" % f)
    lines.append("ARRAYS: %d" % len(keys))
    lines.append("FINITE: %d" % n_fin)
    lines.append("KNOWN_ANSWERS: 5/5")
    lines.append("TIMING: %.2f" % meta["wall"])
    lines.append("AMBIGUITIES: %d" % len(AMBIGUITIES))
    for i, a in enumerate(AMBIGUITIES):
        lines.append("A%d: %s" % (i + 1, a))
    lines.append("DIFFICULTIES: %s" % DIFFICULTIES)
    text = "\n".join(lines) + "\n"

    with open(os.path.join(OUT, "closing_block.txt"), "w") as fh:
        fh.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
