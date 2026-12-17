#!/usr/bin/env python
"""Download, verify and unpack the Zenodo deposit that holds the pair dataset.

The public release does not ship the 3.7 GB pair dataset in git; it lives in a
Zenodo deposit and is fetched once into the data directory that the other
scripts read.  This script

  1. resolves the deposit archive from a DOI (Zenodo REST API), or takes a
     direct archive URL,
  2. downloads it next to the target directory,
  3. unpacks it into --data-dir,
  4. verifies every file against the SHA256SUMS shipped inside the deposit,
  5. prints what was written.

Only the Python standard library is used, so it runs before anything else in
the repository is installed.

The DOI of the deposit is assigned when it is published.  Until then the
placeholder "TBD" makes this script stop with a clear message instead of
guessing a record.

Examples
--------
    python scripts/00_fetch_data.py --doi 10.5281/zenodo.1234567
    python scripts/00_fetch_data.py --doi 10.5281/zenodo.1234567 --data-dir data/zenodo
    python scripts/00_fetch_data.py --url https://zenodo.org/records/1234567/files/dimuon_anchor_data_v1.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DOI_PLACEHOLDER = "TBD"
ZENODO_API = "https://zenodo.org/api/records"
USER_AGENT = "dimuon_anchor-fetch/1.0"
CHUNK = 1 << 20


def repo_data_dir() -> Path:
    """Default target: the data directory of the installed package if available."""
    try:
        from dimuon_anchor.paths import DATA  # noqa: PLC0415
        return Path(DATA)
    except Exception:  # pragma: no cover - only when the package is absent
        return Path(__file__).resolve().parents[1] / "data" / "zenodo"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Download, verify and unpack the Zenodo deposit with the pair dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--doi", default=DOI_PLACEHOLDER,
                   help="DOI of the Zenodo deposit (assigned at publication); "
                        "a bare Zenodo record id is also accepted")
    p.add_argument("--url", default=None,
                   help="download this archive URL directly instead of resolving the DOI")
    p.add_argument("--data-dir", default=None,
                   help="target directory for the unpacked deposit "
                        "(default: <DATA>, i.e. data/zenodo of the release)")
    p.add_argument("--force", action="store_true",
                   help="replace files that already exist in the target directory")
    p.add_argument("--keep-archive", action="store_true",
                   help="keep the downloaded archive next to the target directory")
    p.add_argument("--skip-verify", action="store_true",
                   help="unpack but do not check SHA256SUMS (debugging only)")
    return p.parse_args(argv)


def record_id_from_doi(doi: str) -> str:
    doi = doi.strip().rstrip("/")
    if doi.isdigit():
        return doi
    for prefix in ("10.5281/zenodo.", "10.5281/ZENODO."):
        if doi.startswith(prefix):
            tail = doi[len(prefix):]
            if tail.isdigit():
                return tail
    raise SystemExit(f"cannot read a Zenodo record id from {doi!r}; "
                     f"pass the DOI as 10.5281/zenodo.<id>, the bare record id, or --url")


def resolve_archive_url(doi: str) -> str:
    if doi.strip() == DOI_PLACEHOLDER:
        raise SystemExit(
            "the DOI of the Zenodo deposit is not assigned yet (placeholder \"TBD\").\n"
            "Pass the published DOI with --doi 10.5281/zenodo.<id>, or a direct archive\n"
            "URL with --url.  Nothing was downloaded or changed.")
    rid = record_id_from_doi(doi)
    api = f"{ZENODO_API}/{rid}"
    print(f"resolving {api}")
    req = urllib.request.Request(api, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as fh:
            meta = json.load(fh)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Zenodo API returned HTTP {e.code} for {api}; check the DOI")
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach Zenodo ({e.reason}); pass --url to download offline")
    files = meta.get("files") or []
    if len(files) != 1:
        raise SystemExit(f"the deposit has {len(files)} files; this script expects one archive")
    links = files[0].get("links", {})
    url = links.get("self") or links.get("content") or links.get("download")
    if not url:
        raise SystemExit("the deposit record has no download link")
    size = files[0].get("filesize") or files[0].get("size")
    if size:
        print(f"archive: {files[0].get('key', 'unknown')}  {size/1e6:.1f} MB")
    return url


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    done = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as src, open(dest, "wb") as out:
            while True:
                block = src.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if done % (100 * CHUNK) < CHUNK:
                    print(f"  {done/1e6:8.1f} MB", end="\r", flush=True)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"download failed with HTTP {e.code}: {url}")
    except urllib.error.URLError as e:
        raise SystemExit(f"download failed ({e.reason}): {url}")
    print(f"  {done/1e6:8.1f} MB  done")
    if done == 0:
        raise SystemExit("the downloaded archive is empty")


def extract(archive: Path, target: Path, force: bool) -> int:
    target.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            root = target.resolve()
            for name in names:
                dest = (target / name).resolve()
                if root not in dest.parents and dest != root:
                    raise SystemExit(f"refusing to extract outside the target directory: {name}")
                if dest.exists() and dest.is_file() and not force:
                    raise SystemExit(f"{dest} already exists; pass --force to replace it")
            zf.extractall(target)
            return len(names)
    raise SystemExit(f"{archive} is not a zip archive; the deposit is expected to be a zip")


def verify_checksums(target: Path) -> int:
    sums = target / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"no SHA256SUMS in {target}; the deposit is incomplete")
    checked = 0
    bad = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, rel = line.partition(" ")
        rel = rel.strip().lstrip("*")
        path = target / rel
        if not path.is_file():
            bad.append(f"missing: {rel}")
            continue
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                h.update(block)
        if h.hexdigest() != digest.lower():
            bad.append(f"checksum mismatch: {rel}")
        checked += 1
    if bad:
        for item in bad[:20]:
            print(f"  {item}", file=sys.stderr)
        raise SystemExit(f"{len(bad)} of {checked + len(bad)} files failed verification")
    return checked


def main(argv=None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else repo_data_dir()
    url = args.url or resolve_archive_url(args.doi)

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="dimuon_anchor_fetch_", dir=str(data_dir.parent)))
    archive = tmpdir / "deposit.zip"
    try:
        download(url, archive)
        n_files = extract(archive, data_dir, args.force)
        print(f"unpacked {n_files} entries into {data_dir}")
        if args.skip_verify:
            print("SHA256SUMS verification skipped")
        else:
            checked = verify_checksums(data_dir)
            print(f"SHA256SUMS verified: {checked} files")
        total = sum(p.stat().st_size for p in data_dir.rglob("*") if p.is_file())
        print(f"{data_dir}: {sum(1 for p in data_dir.rglob('*') if p.is_file())} files, "
              f"{total/1e9:.2f} GB")
        return 0
    finally:
        if args.keep_archive:
            keep = data_dir.parent / "deposit.zip"
            shutil.copyfile(archive, keep)
            print(f"archive kept at {keep}")
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
