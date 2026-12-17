# -*- coding: utf-8 -*-
"""Counter-based, event-keyed random numbers for the T8a-r3 identity ladder (R18).

Every chain random draw in the ladder is a deterministic function of
(source event key, repetition index, purpose tag, stream index), never of the
array position.  Two consequences the task book relies on:

* permuting the input events cannot change any histogram (the chain sorts by
  event key internally), and
* the same event in two different chain variants receives exactly the same
  random numbers, so a step-to-step difference contains no extra noise from
  the random number stream.

Implementation: splitmix64 as a stateless counter mixer.  For a given seed the
sequence of 64-bit words is w_i = mix(w_{i-1} + GOLDEN), so the words are a
random-access function of the counter.  Standard normals are produced by
Box-Muller from two 53-bit uniforms.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "GOLDEN",
    "PURPOSES",
    "event_key",
    "normals",
    "uniforms",
]

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_TWO53 = 1.0 / 9007199254740992.0

#: Purpose tags.  Tagging keeps the draws for different roles independent even
#: for the same event and repetition index.
PURPOSES = {
    "world_kernel": 11,
    "kernel": 12,
    "b0_mu1": 21,
    "b0_mu2": 22,
    "pseudo_mu1": 31,
    "pseudo_mu2": 32,
    "mass": 41,
    "bkg_mix": 51,
}


def _mix(x):
    """splitmix64 finalizer on a uint64 array (wraps silently)."""
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def _purpose_code(purpose):
    if isinstance(purpose, str):
        try:
            return PURPOSES[purpose]
        except KeyError:
            raise KeyError("unknown purpose %r" % (purpose,))
    return int(purpose)


def event_key(ids):
    """Map integer event identifiers to well-mixed uint64 keys."""
    arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
    return _mix(arr.view(np.uint64) ^ np.uint64(0x243F6A8885A308D3))


def _seed(key, rep, purpose, stream):
    key = np.asarray(key, dtype=np.uint64)
    r = np.uint64(int(rep) & 0xFFFFFFFF)
    p = np.uint64(_purpose_code(purpose) & 0xFFFFFFFF)
    s = np.uint64(int(stream) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        return _mix(key ^ _mix(r * GOLDEN + p) ^ _mix(s * _M1 + GOLDEN))


def uniforms(key, rep, purpose, count, stream=0):
    """(N, count) uniforms in [0, 1) keyed by (event key, rep, purpose)."""
    key = np.atleast_1d(np.asarray(key, dtype=np.uint64))
    n = key.size
    count = int(count)
    seed = _seed(key, rep, purpose, stream)
    out = np.empty((n, count), dtype=np.float64)
    x = seed
    for j in range(count):
        x = _mix(x + GOLDEN)
        out[:, j] = (x >> np.uint64(11)).astype(np.float64) * _TWO53
    return out


def normals(key, rep, purpose, stream=0):
    """(N, 3) standard normals keyed by (event key, rep, purpose)."""
    u = uniforms(key, rep, purpose, 4, stream=stream)
    u1 = np.maximum(1.0 - u[:, 0], np.finfo(np.float64).tiny)
    r = np.sqrt(-2.0 * np.log(u1))
    a1 = 2.0 * np.pi * u[:, 1]
    u2 = np.maximum(1.0 - u[:, 2], np.finfo(np.float64).tiny)
    r2 = np.sqrt(-2.0 * np.log(u2))
    a2 = 2.0 * np.pi * u[:, 3]
    return np.stack([r * np.cos(a1), r * np.sin(a1), r2 * np.cos(a2)], axis=1)
