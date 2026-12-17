"""FITREV1 real run: the four two-pass fits of SPEC section 7 and answers.npz of section 8."""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitrev  # noqa: E402

OUT = HERE
PAYLOAD = os.path.join(HERE, "payload")


def sha256_norm(path):
    """sha256 with CRLF replaced by LF (text files)."""
    import hashlib
    data = open(path, "rb").read()
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sha256_raw(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t_all = time.time()
    p = fitrev.Problem(PAYLOAD)
    info = p.info
    print("problem: %d parameters, P2 %d rows, P1 %d rows"
          % (p.n_par, p.nrow("P2"), p.nrow("P1")))

    ans = {}
    ans["r_x0"] = p.residual(p.x0, "N", None, "P2")
    ans["r_xt"] = p.residual(p.x_test, "N", None, "P2")
    t0 = time.time()
    ans["J_x0"] = p.jacobian(p.x0, "N", None, "P2")
    print("J_x0 built in %.2f s" % (time.time() - t0))

    runs = {}
    for cfg in ("P2", "P1"):
        for tag, tol in (("adopted", 1e-2), ("tight", 1e-4)):
            key = "%s_%s" % (cfg, tag)
            t0 = time.time()
            res = p.two_pass(p.x0, tol, cfg, trace=None)
            dt = time.time() - t0
            ans[key + "_x1"] = res["x1"]
            ans[key + "_x2"] = res["x2"]
            ans[key + "_chi2"] = res["chi2"]
            ans[key + "_iters"] = res["iters"]
            sd = np.concatenate([np.concatenate(res["sds"][r]) for r in p.resonances])
            ans[key + "_sd"] = sd
            ans[key + "_r2"] = res["r2"]
            ans[key + "_sigma"] = res["sigma"]
            ans[key + "_cov_theta"] = res["cov2"][:12, :12]
            runs[key] = dict(cfg=cfg, tag=tag, tol=tol,
                             chi2=[float(v) for v in res["chi2"]],
                             iters=[int(v) for v in res["iters"]],
                             wall=dt,
                             moves=[float(v) for v in res["moves"][0]],
                             moves2=[float(v) for v in res["moves"][1]],
                             theta=[float(v) for v in res["x2"][:12]],
                             sigma=[float(v) for v in res["sigma"][:12]],
                             sd_len=int(sd.size),
                             r2_len=int(res["r2"].size))
            print("%-12s chi2 = %14.6f %14.6f  iters = %2d %2d  %.1f s"
                  % (key, res["chi2"][0], res["chi2"][1],
                     res["iters"][0], res["iters"][1], dt))

    wall = time.time() - t_all

    np.savez(os.path.join(OUT, "answers.npz"), **ans)

    fin = sum(1 for k in ans if np.all(np.isfinite(ans[k])))
    print("arrays: %d, all-finite: %d" % (len(ans), fin))

    meta = dict(
        spec_sha256=sha256_norm(os.path.join(PAYLOAD, "SPEC.md")),
        input_fit_inputs_sha256=sha256_raw(os.path.join(PAYLOAD, "fit_inputs.npz")),
        input_start_sha256=sha256_norm(os.path.join(PAYLOAD, "start.json")),
        n_arrays=len(ans),
        n_finite=fin,
        wall=wall,
        runs=runs,
        cells={r: p.cells[r] for r in p.resonances},
        m_res=p.m_res,
        prior=[float(v) for v in p.prior],
        names=p.names,
        x0=[float(v) for v in p.x0],
        x_test=[float(v) for v in p.x_test],
        chi2_x0_P2=float(np.dot(ans["r_x0"], ans["r_x0"])),
        chi2_xt_P2=float(np.dot(ans["r_xt"], ans["r_xt"])),
        theta_x0=[float(v) for v in p.x0[:12]],
        theta_xt=[float(v) for v in p.x_test[:12]],
        nrow_P2=p.nrow("P2"), nrow_P1=p.nrow("P1"),
    )
    with open(os.path.join(OUT, "runs.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("wall %.2f s" % wall)


if __name__ == "__main__":
    main()
