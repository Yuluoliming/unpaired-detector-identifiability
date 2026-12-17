#!/usr/bin/env python
"""Stage 01 - build the dimuon-pair datasets from the CMS NanoAOD file.

Thin wrapper around dimuon_anchor.make_pairs.  This is the only stage that
needs the raw NanoAOD file (DIMUON_ANCHOR_NANOAOD); stages 02-07 read the
derived deposit that this stage writes.

The stage is idempotent: when the target directory already holds part-*.npz
shards it prints them and exits 0 unless --force is given.

Usage:
    python scripts/01_build_pairs.py --data-dir "$DIMUON_ANCHOR_DATA"
    python scripts/01_build_pairs.py --sign ss --force

Artifacts (under the data directory):
    datasets/dimuon_pairs_v1/part-*.npz      opposite-sign pairs (default)
    datasets/dimuon_pairs_ss_v1/part-*.npz   same-sign pairs (--sign ss)
    datasets/<name>/manifest.json
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    env = os.environ.get("DIMUON_ANCHOR_REPO")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[1]


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    root = _repo_root()
    data = (Path(args.data_dir).resolve() if args.data_dir
            else Path(os.environ.get("DIMUON_ANCHOR_DATA", root / "data" / "zenodo")).resolve())
    out = (Path(args.out_dir).resolve() if args.out_dir
           else Path(os.environ.get("DIMUON_ANCHOR_OUT", root / "output")).resolve())
    return data, out


def _child_env(data: Path, out: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    src = _repo_root() / "src"
    if (src / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["DIMUON_ANCHOR_DATA"] = str(data)
    env["DIMUON_ANCHOR_OUT"] = str(out)
    if extra:
        env.update(extra)
    return env


def _run(module: str, argv: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-m", f"dimuon_anchor.{module}", *argv]
    print("run:", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(_repo_root()), env=env)
    if proc.returncode:
        raise SystemExit(f"stage failed: dimuon_anchor.{module} exited {proc.returncode}")


def _print_artifact(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"expected artifact was not written: {path}")
    print(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=None,
                    help="data root mirroring the Zenodo deposit (default: DIMUON_ANCHOR_DATA)")
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: DIMUON_ANCHOR_OUT)")
    ap.add_argument("--sign", choices=("os", "ss"), default="os",
                    help="os = opposite-sign physics pairs, ss = same-sign pairs")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even when the dataset already holds shards")
    ap.add_argument("--max-events", type=int, default=0,
                    help="stop after this many events (0 = all)")
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--shard-size", type=int, default=4_000_000,
                    help="pairs per output shard")
    ap.add_argument("--nanoaod", default=None,
                    help="raw NanoAOD file (default: DIMUON_ANCHOR_NANOAOD)")
    args = ap.parse_args()

    data, out = _resolve_paths(args)
    name = "dimuon_pairs_v1" if args.sign == "os" else "dimuon_pairs_ss_v1"
    target = data / "datasets" / name
    shards = sorted(target.glob("part-*.npz"))
    if shards and not args.force:
        print(f"dataset already present in {target} ({len(shards)} shards); "
              "use --force to rebuild", file=sys.stderr)
        for shard in shards:
            _print_artifact(shard)
        manifest = target / "manifest.json"
        if manifest.exists():
            _print_artifact(manifest)
        return 0

    nanoaod = Path(args.nanoaod).resolve() if args.nanoaod else Path(
        os.environ.get("DIMUON_ANCHOR_NANOAOD", data / "Run2012BC_DoubleMuParked_Muons.root"))
    if not nanoaod.is_file():
        raise SystemExit(
            f"raw NanoAOD file not found: {nanoaod}\n"
            "Set DIMUON_ANCHOR_NANOAOD or pass --nanoaod.  The file is only "
            "needed by stage 01; see docs/reproduce.md.")

    argv = [
        "--out", str(target),
        "--sign", args.sign,
        "--max-events", str(args.max_events),
        "--chunk", str(args.chunk),
        "--shard-size", str(args.shard_size),
    ]
    _run("make_pairs", argv, _child_env(data, out, {"DIMUON_ANCHOR_NANOAOD": str(nanoaod)}))

    shards = sorted(target.glob("part-*.npz"))
    if not shards:
        raise SystemExit(f"make_pairs finished but no shards were written under {target}")
    for shard in shards:
        _print_artifact(shard)
    _print_artifact(target / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
