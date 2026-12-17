# -*- coding: utf-8 -*-
"""Thin bootstrap runner for FGV1 Blocks D, E, and F on Google Colab (A100 GPU).

Strictly preserves studies/FGV1/fgv1.py unmodified (checks LF SHA-256 on startup),
redirects the two large chain cache paths to --data on Colab local SSD, builds the
GPU context ONCE, and executes Blocks D (V5), E (V6), and F (V2W + V4) step by step
with immediate per-step stdout streaming and atomic sync to --drive-out.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time


EXPECTED_FGV1_SHA256 = "8f6d28d1f02fcc64438bc58659b240bf8cc95a3faeb7d7dc58db7ac00bdec0be"


def configure_stdio():
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(encoding="utf-8", line_buffering=True)
            except Exception:
                pass


def lf_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def build_schedule(blocks):
    """Build exact ordered list of (block, step_name, json_filename) matching fgv1.py."""
    wanted = set(b.strip().upper() for b in blocks.split(",") if b.strip())
    items = []
    if "D" in wanted:
        for i in range(40):
            items.append(("D", f"V5_{i:02d}", f"v5_b{i:02d}.json"))
    if "E" in wanted:
        for sh in ("slope", "endcap", "step40"):
            for i in range(10):
                items.append(("E", f"V6_{sh}_{i}", f"v6_{sh}_b{i:02d}.json"))
    if "F" in wanted:
        for i in range(100):
            items.append(("F", f"V2W_{i:02d}", f"v2w_b{i:02d}.json"))
        for i in range(25):
            items.append(("F", f"V4_{i:02d}", f"v4_b{i:02d}.json"))
    return items


def valid_part_json(path):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return isinstance(d, dict) and isinstance(d.get("copies"), list) and len(d["copies"]) > 0
    except Exception:
        return False


def format_step_metric(blk, data):
    copies = data["copies"]
    if blk == "D":
        rms = sum(sum(v * v for v in c["pull"][:216]) / 216.0 for c in copies) / len(copies)
        cap = sum(not c["solver"]["stopped_on_stop_line"] for c in copies)
        valve = sum(c["solver"]["above_valve"] for c in copies)
        return f"rms={rms ** 0.5:.3f} cap={cap} valve={valve}"
    if blk == "E":
        xs = [c["X_charge"] for c in copies]
        return f"X=[{min(xs):.1f}..{max(xs):.1f}]"
    if data["step"].startswith("V2W_"):
        mx = max(max(abs(v) for v in c["dK"]) for c in copies)
        return f"max|dK|={mx:.4f}"
    mx = max(max(abs(v) for v in c["dK"]) for c in copies)
    jv = copies[0]["chi2_w2"][1][2]
    return f"J_v={jv:.1f} max|dK|={mx:.4f}"


def main():
    configure_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--drive-out", required=True)
    ap.add_argument("--blocks", default="D,E,F")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    data_dir = os.path.abspath(args.data)
    drive_out = os.path.abspath(args.drive_out)
    fgv1_dir = os.path.join(repo, "studies", "FGV1")
    fgv1_path = os.path.join(fgv1_dir, "fgv1.py")

    if not os.path.exists(fgv1_path):
        raise FileNotFoundError("Missing frozen fgv1.py: " + fgv1_path)
    got_sha = lf_sha256(fgv1_path)
    if got_sha != EXPECTED_FGV1_SHA256:
        raise RuntimeError(f"fgv1.py sha256 mismatch: {got_sha} != {EXPECTED_FGV1_SHA256}")

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    # Preserve sys.argv semantics expected by fgv1/_EARLY before importing fgv1
    sys.path.insert(0, fgv1_dir)
    saved_argv = list(sys.argv)
    sys.argv = [fgv1_path, "--step", "S0_KA", "--out", fgv1_dir]
    if os.environ.get("QC_CPU") == "1":
        sys.argv.append("--cpu")
    import fgv1  # noqa: E402
    sys.argv = saved_argv

    # Patch ONLY the two large external chain cache paths to --data
    z_cache = os.path.join(data_dir, "z_chain_s1.npz")
    j_cache = os.path.join(data_dir, "j_chain.npz")
    fgv1.ND.NJ.RES["Z"]["cache"] = z_cache
    fgv1.ND.NJ.RES["J"]["cache"] = j_cache
    fgv1.ND.NJ.RES["Jc"]["cache"] = j_cache

    req_cen = [
        "cen_inj1.npz",
        "cen_v6_slope.npz", "cen_v6_endcap.npz", "cen_v6_step40.npz",
        "cen_empty_w1.npz", "cen_empty_w3.npz",
        "cen_tail_w1.npz", "cen_tail_w2.npz", "cen_tail_w3.npz",
    ]
    missing_cen = [f for f in req_cen if not os.path.exists(os.path.join(fgv1_dir, "parts", f))]
    if missing_cen:
        raise FileNotFoundError("Missing cen files: " + ", ".join(missing_cen))

    if args.verify_only:
        print(f"VERIFY_OK | fgv1_sha256={got_sha} | cen_files={len(req_cen)} | torch={fgv1.torch.__version__}", flush=True)
        return

    for p in (z_cache, j_cache):
        if not os.path.exists(p):
            raise FileNotFoundError("Missing large chain cache on Colab SSD: " + p)

    os.makedirs(drive_out, exist_ok=True)
    schedule = build_schedule(args.blocks)
    total = len(schedule)

    print(f"Building GPU context once for {total} batches (blocks={args.blocks})...", flush=True)
    t_init = time.time()
    ctx = fgv1.build_ctx()
    dev_name = fgv1.torch.cuda.get_device_name(0) if fgv1.torch.cuda.is_available() else "CPU"
    print(
        f"CTX READY in {time.time() - t_init:.1f}s | GPU={dev_name} | "
        f"Z={ctx['bz'].nrow}/{ctx['bz'].G} J={ctx['bj'].nrow}/{ctx['bj'].G} Q={ctx['cb'].nrow}",
        flush=True,
    )

    t_start = time.time()
    done_times = []
    colab_log = os.path.join(drive_out, "colab_run.log")

    for idx, (blk, step, jname) in enumerate(schedule, 1):
        dst = os.path.join(drive_out, jname)
        src = os.path.join(fgv1_dir, "parts", jname)
        if valid_part_json(dst):
            print(f"[{idx:3d}/{total}] SKIP {step} (already in Drive)", flush=True)
            continue

        t0 = time.time()
        if step.startswith("V5_"):
            bidx, lo, hi = fgv1.parse_batch(step, "V5_", fgv1.N_WORLD, fgv1.BATCH_MAIN)
            fgv1.step_replica_batch(ctx, "V5", "cen_inj1.npz", 2, lo, hi, bidx)
        elif step.startswith("V6_"):
            for sh, sidx in (("slope", 3), ("endcap", 4), ("step40", 5)):
                pref = f"V6_{sh}_"
                if step.startswith(pref):
                    bidx, lo, hi = fgv1.parse_batch(step, pref, fgv1.N_V6, fgv1.BATCH_MAIN)
                    fgv1.step_v6_batch(ctx, sh, sidx, lo, hi, bidx)
                    break
        elif step.startswith("V2W_"):
            bidx, lo, hi = fgv1.parse_batch(step, "V2W_", fgv1.N_WORLD, fgv1.BATCH_V2W)
            fgv1.step_v2w_batch(ctx, lo, hi, bidx)
        elif step.startswith("V4_"):
            bidx, lo, hi = fgv1.parse_batch(step, "V4_", fgv1.N_V4, fgv1.BATCH_V4)
            fgv1.step_v4_batch(ctx, lo, hi, bidx)
        else:
            raise ValueError("Unsupported step: " + step)

        tmp_dst = dst + ".tmp"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)

        with open(dst, "r", encoding="utf-8") as fh:
            jdata = json.load(fh)
        metric = format_step_metric(blk, jdata)
        dt = time.time() - t0
        done_times.append(dt)
        avg = sum(done_times) / len(done_times)
        rem = total - idx
        eta_m = (avg * rem) / 60.0
        elap_m = (time.time() - t_start) / 60.0
        now_str = time.strftime("%H:%M:%S")
        line = f"[{idx:3d}/{total}] {now_str} | {step:13s} | {metric} | {dt:5.1f}s | elapsed {elap_m:5.1f}m | ETA {eta_m:5.1f}m | synced"
        print(line, flush=True)
        with open(colab_log, "a", encoding="utf-8", newline="\n") as lfh:
            lfh.write(line + "\n")

        if fgv1.torch.cuda.is_available():
            fgv1.torch.cuda.empty_cache()

    print(f"ALL DONE ({total} steps, total elapsed {(time.time() - t_start)/60.0:.1f} min).", flush=True)


if __name__ == "__main__":
    main()
