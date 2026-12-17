# -*- coding: utf-8 -*-
"""ENV1 driver -- what a process started by the executor can do on this machine.  Nothing physical is computed.

Run only as: "<PY>" -B "<OUT>\\env1.py" --step <S1 | S5>

Two tasks stopped on the executor's environment, not on their content (JPG1: WSL could not be started;
JPG1M: a folder on drive E could not be created).  Before the injection test of the fit is handed over, this
task measures what that test needs: the graphics card from a process the executor starts (a known answer
computed on it, random numbers made on it, 3 GiB of its memory), reading a file on drive E, writing a file
inside the output folder.  Every item is recorded with its error text when it fails; S1 itself fails only
when it cannot write its own record.
"""
import os
import sys
import time

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

SANDBOX = os.environ.get("ENV1_SANDBOX") == "1"        # the author's run-through; never set in the task
TASK = T.Task("ENV1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_environment.json")
P_E_FILE = os.path.join("D:" + os.sep, "otus_program_data", "JPG1", "part_01.npz")
GIB = 1024 ** 3
N_BIG = 3 * GIB // 4                          # float32 elements of a 3 GiB array (the fit's peak was 2.2 GB)
N_DRAW = 4000000                              # normal numbers drawn on the card
# With 4,000,000 standard normal numbers the mean has error 5.0e-4 and the standard deviation 3.5e-4;
# the bounds below are 5 errors.
MEAN_MAX, SD_DEV_MAX = 5 * 5.0e-4, 5 * 3.54e-4


def attempt(fn):
    """Result of one item: {"ok": bool, ...values} or {"ok": False, "error": text}."""
    t0 = time.time()
    try:
        out = fn()
        out["seconds"] = time.time() - t0
        return out
    except Exception as exc:                  # every failure is a read-out here, not a stop
        return {"ok": False, "error": "{}: {}".format(type(exc).__name__, str(exc)[:300]), "seconds": time.time() - t0}


def item_cuda():
    import torch
    ok = bool(torch.cuda.is_available())
    out = {"ok": ok, "torch": str(torch.__version__), "cuda_available": ok}
    if ok:
        free, total = torch.cuda.mem_get_info()
        out.update({"device": torch.cuda.get_device_name(0), "free_gib": free / GIB, "total_gib": total / GIB})
    return out


def item_known_answer():
    import torch
    a = torch.arange(6.0, dtype=torch.float64, device="cuda").reshape(2, 3)
    got = (a @ a.T).cpu().numpy().tolist()
    idx = torch.tensor([0, 1, 0, 2, 1], device="cuda")
    add = torch.zeros(3, dtype=torch.float64, device="cuda").index_add_(0, idx, torch.arange(5.0, dtype=torch.float64, device="cuda"))
    got2 = add.cpu().numpy().tolist()
    return {"ok": bool(got == [[5.0, 14.0], [14.0, 50.0]] and got2 == [2.0, 5.0, 3.0]), "matmul": got, "index_add": got2}


def item_random():
    import torch
    gen = torch.Generator(device="cuda")
    gen.manual_seed(73730001)
    x = torch.randn(N_DRAW, generator=gen, device="cuda", dtype=torch.float64)
    mean, sd = float(x.mean()), float(x.std())
    gen.manual_seed(73730001)
    again = torch.randn(N_DRAW, generator=gen, device="cuda", dtype=torch.float64)
    same = bool(torch.equal(x, again))
    return {"ok": bool(abs(mean) <= MEAN_MAX and abs(sd - 1.0) <= SD_DEV_MAX and same), "mean": mean, "sd": sd,
            "same_seed_same_numbers": same}


def item_memory():
    import torch
    torch.cuda.reset_peak_memory_stats()
    x = torch.ones(N_BIG, dtype=torch.float32, device="cuda")
    total = float(x.sum())                    # 3 * 2^28 ones: exact in single precision
    peak = torch.cuda.max_memory_allocated() / GIB
    del x
    torch.cuda.empty_cache()
    return {"ok": bool(total == float(N_BIG)), "sum": total, "expected": float(N_BIG), "peak_gib": peak}


def item_read_e():
    with np.load(P_E_FILE) as z:
        n = int(z["m"].size)
    return {"ok": bool(n > 0), "rows": n, "bytes": int(os.path.getsize(P_E_FILE))}


def item_write_out():
    d = TASK.path("work")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "written.npz")
    np.savez_compressed(p, x=np.arange(10))
    with np.load(p) as z:
        back = z["x"].tolist()
    return {"ok": bool(back == list(range(10))), "bytes": int(os.path.getsize(p))}


ITEMS = (("graphics_card_visible", item_cuda), ("known_answer_on_the_card", item_known_answer),
         ("random_numbers_on_the_card", item_random), ("three_gib_on_the_card", item_memory),
         ("read_a_file_on_drive_e", item_read_e), ("write_inside_the_output_folder", item_write_out))


def run_s1():
    out = {"step": "S1", "sandbox": SANDBOX, "frozen": TASK.hashes(), "env": T.env_versions(("numpy", "torch")),
           "python": sys.version.split()[0], "cpu_count": os.cpu_count(), "items": {}}
    for name, fn in ITEMS:
        out["items"][name] = attempt(fn)
        print(name, out["items"][name]["ok"])
    out["available"] = {k: bool(v["ok"]) for k, v in out["items"].items()}
    out["all_pass"] = True                    # S1 measures; the read-out is in "available"
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "可用：{}；不可用：{}".format(
        "、".join(k for k, v in out["available"].items() if v) or "-",
        "、".join(k for k, v in out["available"].items() if not v) or "-")}


def run_s5():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    lines = ["ENV1：S1 {}".format("做了" if s1 is not None else "没有做")]
    for name, _ in ITEMS:
        it = T.get(s1, "items", name)
        if it is None:
            lines.append("{}：未完成".format(name))
        else:
            rest = {k: v for k, v in it.items() if k != "ok"}
            lines.append("{}：{}；{}".format(name, T.yes_no(it["ok"]), rest))
    lines.append("修正次数 {}".format(TASK.fixes()["n"]))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1 if s1 is not None else None, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {"S1": "六项各自记下可用或不可用（不可用的带报错原文）；这一步只测量，不设通过线",
          "S5": "ENV1_CLOSING_BLOCK.txt 写出"}
STEPS = {"S1": run_s1, "S5": run_s5}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
