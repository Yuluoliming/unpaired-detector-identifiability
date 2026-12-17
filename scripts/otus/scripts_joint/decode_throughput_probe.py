#!/usr/bin/env python
"""Measure decode throughput of a frozen response model (fast-simulator claim).

`--events` truth events are decoded in batches; the script reports wall time for
model load, warm-up, and decode, plus events/second. Read-only.

    python scripts_joint/decode_throughput_probe.py --events 200000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
                   Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from decode_prior import load_frozen_model  # noqa: E402
from fixed_z_noise_budget import load_fixed_z  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_D3b" / "best_model.pt")
    parser.add_argument("--prior", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5")
    parser.add_argument("--events", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--core", type=float, default=1.0)
    parser.add_argument("--tail", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    start = time.perf_counter()
    model, _checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    model.eval()
    load_time = time.perf_counter() - start

    z, _info = load_fixed_z(args.prior.expanduser().resolve(), events=int(args.events),
                            seed=20261006, component_id=0)
    model.decoder.set_noise_multipliers(args.core, args.tail)

    def decode(count: int) -> float:
        began = time.perf_counter()
        with torch.no_grad():
            for start_index in range(0, count, args.batch_size):
                block = z[start_index:start_index + args.batch_size]
                values = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32,
                                         device=device)
                model.decode(values)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - began

    warm = decode(min(2 * args.batch_size, len(z)))
    elapsed = decode(len(z))
    print(f"device            : {device}")
    print(f"model load        : {load_time:.2f} s")
    print(f"warm-up decode    : {warm:.3f} s for {min(2 * args.batch_size, len(z)):,} events")
    print(f"decode {len(z):>9,} events: {elapsed:.3f} s "
          f"-> {len(z) / elapsed:,.0f} events/s, batch {args.batch_size}")
    print(f"projection        : 1e6 events ~ {1.0e6 / (len(z) / elapsed):.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
