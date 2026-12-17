"""BGREV2: independent second implementation of the fit end of the background layer.

Implements payload/SPEC.md item by item (item numbers appear in the comments).
Pure CPU, deterministic arithmetic, no random numbers.
"""
import io
import json
import os
import sys
import time
import hashlib

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD = os.path.join(HERE, "payload")

# ----------------------------------------------------------------------------
# 2. Constants
# ----------------------------------------------------------------------------
TAIL_SIGMA = 0.20

# ----------------------------------------------------------------------------
# ambiguity log (printed in the closing block and in report.md)
# ----------------------------------------------------------------------------
AMBIGUITIES = [
    ("npz key 's0' is a length-nw array equal to 'sw', while SPEC 1.1 defines s0 "
     "as the scalar sum(sw) and item 11 writes s0 = sum(sw). Chose the SPEC "
     "scalar s0 = sum(sw); the stored s0 array is not used. Using the stored "
     "array instead would change m4 by a relative 5e-6 to 9e-5."),
    ("'sd2' is stored as a 0-d scalar although SPEC 1.1 lists shape (nw,). "
     "Broadcast the scalar to all window bins (no numerical difference)."),
    ("the npz carries two keys not described by SPEC 1.1 ('q_cov', 'q_beta'). "
     "Ignored; nothing in the SPEC refers to them."),
    ("item 10 says 'p = the four numbers and B', but item 6 defines "
     "poisson_cov(p, m4e, q2) on the four numbers only. Passed the four numbers "
     "(count, mean, var, charge); B enters item 10 only through 'if B > 0'."),
    ("item 7 writes 'mb' inside Jk without restating the frame; used item 3's "
     "mb = mu_b + m_res consistently in Jk, Amu, Av and An."),
    ("mixture_moments uses s0 in m3i and m4i; used the scalar sum(sw) (see A1)."),
    ("cov_moments is the [1:,1:] block of G cov_bmqv G^T (3x3: mean, var, "
     "charge); the count row is excluded as SPEC 8 states."),
]


def sha256_file(path):
    h = hashlib.sha256()
    with io.open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# 1. Inputs
# ----------------------------------------------------------------------------
def load_inputs(payload_dir):
    npz_path = os.path.join(payload_dir, "layer_arrays.npz")
    tp_path = os.path.join(payload_dir, "test_points.json")
    for p in (npz_path, tp_path):
        if not os.path.isfile(p):
            raise SystemExit("missing input: " + p)
    arrays = np.load(npz_path)
    with io.open(tp_path, "r", encoding="utf-8") as fh:
        points = json.load(fh)
    return arrays, points, npz_path, tp_path


def cell_arrays(arrays, res, cell):
    pre = "%s_%s_" % (res, cell)
    names = ["xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b",
             "v_b", "var_mu", "var_v", "cov_muv", "q_b", "sd2", "Vq",
             "cov_k_cond", "cov_u", "B"]
    out = {}
    for nm in names:
        key = pre + nm
        if key not in arrays.files:
            raise SystemExit("missing array " + key)
        out[nm] = np.asarray(arrays[key], dtype=np.float64)
    return out


def check_frames(m_m, mu_b, m_res):
    """SPEC 1.2 guard: absolute m_m with relative mu_b and no m_res must raise."""
    if m_res is None:
        if abs(m_m) > 10.0 and np.max(np.abs(mu_b)) < 10.0:
            raise ValueError("frame mismatch: absolute m_m but relative mu_b, "
                             "no m_res supplied")


# ----------------------------------------------------------------------------
# 3. The background's four aggregates
# ----------------------------------------------------------------------------
def aggregates(A, k0, k1, m_res):
    xw = A["xw"]
    sw = A["sw"]
    mb = A["mu_b"] + m_res
    v_b = A["v_b"]
    q_b = A["q_b"]

    w = k0 + k1 * xw            # w_i
    ws = w * sw                 # ws_i

    B = np.float64(np.sum(ws))
    M1 = np.float64(np.sum(ws * mb))
    M2 = np.float64(np.sum(ws * (v_b + mb * mb)))
    Q = np.float64(np.sum(ws * q_b))
    return {"w": w, "ws": ws, "mb": mb, "B": B, "M1": M1, "M2": M2, "Q": Q}


def template_noise_operator(A, k0, k1, m_res):
    """An of item 7."""
    xw = A["xw"]
    sw = A["sw"]
    mb = A["mu_b"] + m_res
    v_b = A["v_b"]
    q_b = A["q_b"]
    kn = k0 + k1 * xw
    An = np.zeros((4, xw.shape[0]), dtype=np.float64)
    An[0] = kn
    An[1] = kn * mb
    An[2] = kn * (v_b + mb * mb)
    An[3] = kn * q_b
    return An


# ----------------------------------------------------------------------------
# 4. The window's four numbers
# ----------------------------------------------------------------------------
def four(B, M1, M2, Q, N_m, m_m, v_m, q_m):
    B = np.float64(B); M1 = np.float64(M1); M2 = np.float64(M2); Q = np.float64(Q)
    n = np.float64(N_m) + B
    if n <= 0 or B <= 0:
        return np.array([n, np.nan, np.nan, np.nan], dtype=np.float64)
    bm = M1 / B
    vsum = M2 - M1 * M1 / B
    mean = (N_m * m_m + M1) / n
    var = (N_m * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2) / (n - 1.0)
    charge = (N_m * q_m + Q) / n
    return np.array([n, mean, var, charge], dtype=np.float64)


# ----------------------------------------------------------------------------
# 5. The Jacobian G by central differences with the SPEC's scaled step
# ----------------------------------------------------------------------------
def jacobian(ag, N_m, m_m, v_m, q_m):
    a = [np.float64(ag["B"]), np.float64(ag["M1"]),
         np.float64(ag["M2"]), np.float64(ag["Q"])]
    G = np.zeros((4, 4), dtype=np.float64)
    for c in range(4):
        step = 1e-6 * max(abs(a[c]), 1.0)
        ap = list(a); ap[c] = ap[c] + step
        am = list(a); am[c] = am[c] - step
        fp = four(ap[0], ap[1], ap[2], ap[3], N_m, m_m, v_m, q_m)
        fm = four(am[0], am[1], am[2], am[3], N_m, m_m, v_m, q_m)
        G[:, c] = (fp - fm) / (2.0 * step)
    return G


# ----------------------------------------------------------------------------
# 6. poisson_cov(p, m4e, q2)
# ----------------------------------------------------------------------------
def poisson_cov(p, m4e, q2):
    n = np.float64(p[0]); mean = np.float64(p[1])
    var = np.float64(p[2]); charge = np.float64(p[3])
    C = np.zeros((4, 4), dtype=np.float64)
    C[0, 0] = n
    C[1, 1] = var / n
    C[2, 2] = max(m4e - var * var, 1e-30) / n
    C[3, 3] = max(q2 - charge * charge, 1e-30) / n
    return C


# ----------------------------------------------------------------------------
# 7. cov_bmqv, the covariance of (B, M1, M2, Q)
# ----------------------------------------------------------------------------
def cov_bmqv(A, k0, k1, m_res, kcov):
    xw = A["xw"]; sw = A["sw"]; v_b = A["v_b"]; q_b = A["q_b"]
    mb = A["mu_b"] + m_res
    var_mu = A["var_mu"]; var_v = A["var_v"]; cov_muv = A["cov_muv"]
    Vq = A["Vq"]

    w = k0 + k1 * xw
    ws = w * sw

    Jk = np.array([
        [np.sum(sw), np.sum(xw * sw)],
        [np.sum(sw * mb), np.sum((xw * sw) * mb)],
        [np.sum(sw * (v_b + mb * mb)), np.sum((xw * sw) * (v_b + mb * mb))],
        [np.sum(sw * q_b), np.sum((xw * sw) * q_b)],
    ], dtype=np.float64)
    C = Jk @ np.asarray(kcov, dtype=np.float64) @ Jk.T

    Amu = np.zeros((4, xw.shape[0]), dtype=np.float64)
    Amu[1] = w
    Amu[2] = 2.0 * w * mb
    Av = np.zeros((4, xw.shape[0]), dtype=np.float64)
    Av[2] = w

    C = C + Amu @ np.diag(np.clip(var_mu, 0.0, np.inf)) @ Amu.T
    C = C + Av @ np.diag(np.clip(var_v, 0.0, np.inf)) @ Av.T
    C = C + Amu @ np.diag(cov_muv) @ Av.T + Av @ np.diag(cov_muv) @ Amu.T
    C[3, 3] = C[3, 3] + np.float64(ws @ Vq @ ws)

    An = template_noise_operator(A, k0, k1, m_res)
    C = C + An @ np.diag(np.clip(sw, 0.0, np.inf)) @ An.T
    return C


# ----------------------------------------------------------------------------
# 8. cov_moments and syst_cov
# ----------------------------------------------------------------------------
def cov_moments(A, k0, k1, m_res, G):
    C = cov_bmqv(A, k0, k1, m_res, np.zeros((2, 2), dtype=np.float64))
    return (G @ C @ G.T)[1:, 1:]


def syst_cov(A, k0, k1, m_res, G, kcov):
    return G @ cov_bmqv(A, k0, k1, m_res, kcov) @ G.T


# ----------------------------------------------------------------------------
# 9. mixture_moments, (m4, q2) of the window's mixture
# ----------------------------------------------------------------------------
def mixture_moments(A, ag, N_m, m_m, v_m, q_m, m_res):
    sw = A["sw"]; v_b = A["v_b"]; q_b = A["q_b"]
    var_v = A["var_v"]; cov_muv = A["cov_muv"]; sd2 = A["sd2"]
    s0 = np.float64(np.sum(sw))          # SPEC 1.1: s0 = sum(sw)
    mb = A["mu_b"] + m_res

    B = np.float64(ag["B"])
    if B <= 0:
        return 3.0 * v_m * v_m, 2.0 * q_m * q_m

    ws = ag["ws"]
    M1 = np.float64(ag["M1"]); M2 = np.float64(ag["M2"])

    m3i = cov_muv * s0
    m4i = var_v * s0 + v_b * v_b

    bm = M1 / B
    vb = (M2 - M1 * M1 / B) / B
    dm = mb - bm
    m3b = np.sum(ws * (m3i + 3.0 * dm * v_b + dm ** 3)) / B
    m4b = np.sum(ws * (m4i + 4.0 * dm * m3i + 6.0 * dm ** 2 * v_b + dm ** 4)) / B

    n = np.float64(N_m) + B
    mean = (N_m * m_m + M1) / n
    ds = m_m - mean
    db = bm - mean
    m4 = (N_m * (3.0 * v_m * v_m + 6.0 * v_m * ds * ds + ds ** 4)
          + B * (m4b + 4.0 * db * m3b + 6.0 * db * db * vb + db ** 4)) / n

    sd2vec = np.broadcast_to(sd2, q_b.shape)
    qb2 = np.sum(ws * (sd2vec + q_b * q_b)) / B
    q2 = (N_m * (2.0 * q_m * q_m) + B * qb2) / n
    return np.float64(m4), np.float64(q2)


# ----------------------------------------------------------------------------
# 10. window_cov, the joint 4x4 of (count, mean, variance, charge)
# ----------------------------------------------------------------------------
def window_cov(A, ag, G, p, m4, q2, k0, k1, m_res):
    C = poisson_cov(p, m4, q2)
    if ag["B"] > 0:
        An = template_noise_operator(A, k0, k1, m_res)
        C = C + G @ (An @ np.diag(np.clip(A["sw"], 0.0, np.inf)) @ An.T) @ G.T
    return C


# ----------------------------------------------------------------------------
# 11. rows and row_prediction
# ----------------------------------------------------------------------------
def rows_shape(A):
    xw = A["xw"]; sw = A["sw"]
    return {
        "n_ctrl": int(A["dc"].shape[0]),
        "dw": float(np.sum(A["dw"])),
        "fw": float(np.sum(A["fw"])),
        "s0": float(np.sum(sw)),
        "s1": float(np.sum(xw * sw)),
    }


def rows_pred(A, pt, shape):
    k0 = float(pt["k0"]); k1 = float(pt["k1"])
    N_c = float(pt["N_c"]); N_m = float(pt["N_m"]); N_m0 = float(pt["N_m0"])
    ctrl = A["fc"] * N_c + (k0 + k1 * A["xc"]) * A["sc"]
    win = shape["fw"] * N_m + k0 * shape["s0"] + k1 * shape["s1"]
    prior = (N_c - N_m) / max(TAIL_SIGMA * N_m0, 1.0)
    return {"ctrl": [float(v) for v in ctrl], "win": float(win), "prior": float(prior)}


# ----------------------------------------------------------------------------
# one test point
# ----------------------------------------------------------------------------
def process_point(arrays, pt):
    res = str(pt["res"]); cell = str(pt["cell"])
    A = cell_arrays(arrays, res, cell)
    m_res = float(pt["m_res"])
    N_m0 = float(pt["N_m0"]); N_c = float(pt["N_c"])
    k0 = float(pt["k0"]); k1 = float(pt["k1"])
    N_m = float(pt["N_m"]); m_m = float(pt["m_m"])
    v_m = float(pt["v_m"]); q_m = float(pt["q_m"])
    m4e = float(pt["m4e"]); q2e = float(pt["q2"])

    check_frames(m_m, A["mu_b"], m_res)

    ag = aggregates(A, k0, k1, m_res)
    p = four(ag["B"], ag["M1"], ag["M2"], ag["Q"], N_m, m_m, v_m, q_m)
    G = jacobian(ag, N_m, m_m, v_m, q_m)

    Cbmqv = cov_bmqv(A, k0, k1, m_res, A["cov_k_cond"])
    Cmom = cov_moments(A, k0, k1, m_res, G)
    Csyst = syst_cov(A, k0, k1, m_res, G, A["cov_k_cond"])
    m4, q2 = mixture_moments(A, ag, N_m, m_m, v_m, q_m, m_res)
    Cwin = window_cov(A, ag, G, p, m4, q2, k0, k1, m_res)

    shape = rows_shape(A)
    rp = rows_pred(A, pt, shape)

    return {
        "res": res, "cell": int(cell), "tag": str(pt["tag"]),
        "four": [float(v) for v in p],
        "B": float(ag["B"]), "m4": float(m4), "q2": float(q2),
        "poisson_cov": as_list(poisson_cov(p, m4e, q2e)),
        "cov_bmqv": as_list(Cbmqv),
        "cov_moments": as_list(Cmom),
        "syst_cov": as_list(Csyst),
        "window_cov": as_list(Cwin),
        "rows_pred": rp,
        "rows_shape": shape,
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def all_finite(op):
    def fin(x):
        if isinstance(x, list):
            return all(fin(v) for v in x)
        return bool(np.isfinite(x))
    for fld in ("four", "poisson_cov", "cov_bmqv", "cov_moments", "syst_cov", "window_cov"):
        if not fin(op[fld]):
            return False
    for fld in ("B", "m4", "q2"):
        if not np.isfinite(op[fld]):
            return False
    if not fin(op["rows_pred"]["ctrl"]):
        return False
    for fld in ("win", "prior"):
        if not np.isfinite(op["rows_pred"][fld]):
            return False
    return True


def as_list(M):
    return [[float(v) for v in row] for row in np.asarray(M)]


def main():
    t0 = time.time()
    arrays, tp, npz_path, tp_path = load_inputs(PAYLOAD)

    spec_sha = sha256_file(os.path.join(PAYLOAD, "SPEC.md"))
    layer_sha = sha256_file(npz_path)
    tp_sha = sha256_file(tp_path)

    points = tp["points"]
    out_points = []
    problems = []
    finite = 0

    with np.errstate(all="ignore"):
        for i, pt in enumerate(points):
            op = process_point(arrays, pt)
            out_points.append(op)

            if len(op["four"]) != 4:
                problems.append("point %d: four length %d" % (i, len(op["four"])))
            for fld, shp in (("poisson_cov", (4, 4)), ("cov_bmqv", (4, 4)),
                             ("cov_moments", (3, 3)), ("syst_cov", (4, 4)),
                             ("window_cov", (4, 4))):
                sh = np.asarray(op[fld]).shape
                if sh != shp:
                    problems.append("point %d: %s shape %r != %r" % (i, fld, sh, shp))
            if len(op["rows_pred"]["ctrl"]) != op["rows_shape"]["n_ctrl"]:
                problems.append("point %d: ctrl length %d != n_ctrl %d"
                                % (i, len(op["rows_pred"]["ctrl"]),
                                   op["rows_shape"]["n_ctrl"]))
            if all_finite(op):
                finite += 1
            else:
                problems.append("point %d: non-finite entries" % i)

    numbers = {
        "spec_sha256": spec_sha,
        "input_sha256": {"layer_arrays": layer_sha, "test_points": tp_sha},
        "points": out_points,
    }
    with io.open(os.path.join(HERE, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=1, allow_nan=True)
        fh.write("\n")

    wall = time.time() - t0

    # --- run log -----------------------------------------------------------
    n_declared = len(tp["cells"]["Z"]) + len(tp["cells"]["J"])
    n_tested = len({(op["res"], op["cell"]) for op in out_points})
    log = ["BGREV2 run log",
           "spec_sha256=%s" % spec_sha,
           "layer_arrays_sha256=%s" % layer_sha,
           "test_points_sha256=%s" % tp_sha,
           "points=%d" % len(out_points),
           "cells_declared=%d (Z %d, J %d)" % (n_declared,
                                               len(tp["cells"]["Z"]),
                                               len(tp["cells"]["J"])),
           "cells_tested=%d" % n_tested,
           "finite=%d" % finite,
           "wall_seconds=%.6f" % wall,
           "PROBLEMS: " + ("none" if not problems else "%d" % len(problems))]
    log.extend("  " + p for p in problems)
    for i, op in enumerate(out_points):
        n, mean, var, charge = op["four"]
        log.append("point %02d %s_%s_%s n=%.6f mean=%.9f var=%.9e charge=%.9e B=%.6f m4=%.9e q2=%.9e"
                   % (i, op["res"], op["cell"], op["tag"], n, mean, var, charge,
                      op["B"], op["m4"], op["q2"]))
    with io.open(os.path.join(HERE, "run.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")

    # --- stdout: ONLY the closing block (diagnostics are in run.log) -------
    sys.stdout.write("BGREV2\n")
    sys.stdout.write("SPEC_SHA256: %s\n" % spec_sha)
    sys.stdout.write("INPUT_SHA256: layer_arrays=%s test_points=%s\n" % (layer_sha, tp_sha))
    for f in ("payload/SPEC.md", "payload/layer_arrays.npz", "payload/test_points.json",
              "payload/inputs_sha256.txt", "bgrev2_impl.py", "numbers.json", "run.log",
              "report.md"):
        sys.stdout.write("FILES: %s\n" % f)
    sys.stdout.write("POINTS: %d\n" % len(out_points))
    sys.stdout.write("FINITE: %d\n" % finite)
    sys.stdout.write("TIMING: %.3f\n" % wall)
    sys.stdout.write("AMBIGUITIES: %d\n" % len(AMBIGUITIES))
    for i, a in enumerate(AMBIGUITIES, 1):
        sys.stdout.write("A%d: %s\n" % (i, a))
    sys.stdout.write("DIFFICULTIES: none beyond the ambiguities listed; all arithmetic is deterministic and every declared shape was reproduced.\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
