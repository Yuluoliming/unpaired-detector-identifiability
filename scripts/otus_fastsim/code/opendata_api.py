"""CERN Open Data API helper.

Saves every raw response under data_inventory/raw/ and enforces >=1 s between
network requests (task rule D2.1).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw")
BASE = "https://opendata.cern.ch/api/records/"

_last_call = [0.0]


def _throttle(min_gap: float = 1.1) -> None:
    dt = time.time() - _last_call[0]
    if dt < min_gap:
        time.sleep(min_gap - dt)
    _last_call[0] = time.time()


def _slug(text: str, maxlen: int = 90) -> str:
    s = re.sub(r"[^A-Za-z0-9_.&-]+", "_", text).strip("_")
    return s[:maxlen] if s else "query"


def fetch(url: str, fname: str | None = None, retries: int = 4) -> dict:
    """GET `url`, return parsed JSON, and persist the raw body.

    `fname` is the file name inside data_inventory/raw/ (no extension added).
    """
    _throttle()
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "otus-fastsim-T1/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
            data = json.loads(body)
            if fname:
                path = os.path.join(RAW, fname + ".json")
                with open(path, "wb") as fh:
                    fh.write(body)
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"failed {url}: {last_err}")


def search(params: dict, tag: str) -> dict:
    """Faceted search. Returns the raw response; saved as raw/search_<tag>.json."""
    q = urllib.parse.urlencode(params, doseq=True)
    return fetch(BASE + "?" + q, fname="search_" + _slug(tag))


def record(recid: int | str) -> dict:
    return fetch(f"{BASE}{recid}", fname=f"record_{recid}")


def compact_hit(hit: dict) -> dict:
    m = hit.get("metadata", {}) or {}
    dist = m.get("distribution", {}) or {}
    typ = m.get("type", {}) or {}
    return {
        "recid": hit.get("id"),
        "title": m.get("title"),
        "type": typ.get("primary"),
        "subtype": typ.get("secondary"),
        "experiment": m.get("experiment"),
        "date_published": m.get("date_published"),
        "formats": dist.get("formats"),
        "number_events": dist.get("number_events"),
        "number_files": dist.get("number_files"),
        "size": dist.get("size"),
    }
