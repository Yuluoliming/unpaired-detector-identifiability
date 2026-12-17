"""REV19: second implementation of the J/psi model-sample weight.

Everything here is written from task_book/REV19_payload/README_FOR_THE_SECOND_IMPLEMENTER.md
alone.  No other implementation or result was read.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import ast
import math
import struct
import zipfile

import numpy as np

KIT = r"D:\otus_program_data\weights_background_review_kit\j"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV19"

XL = math.log(22.0 / 30.0)

# ---------------------------------------------------------------- bins (section 3)
E_LO = np.array([3.5, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12, 13, 14, 16, 18,
                 20, 25, 30, 40, 1e9], dtype=float)
E_HI = np.array([3.5, 6, 8, 10, 11, 12, 12.5, 13, 13.5, 14, 15, 16, 17, 18, 20, 22,
                 25, 30, 40, 60, 1e9], dtype=float)


def _make_pt_edges():
    edges = [10.0]
    while edges[-1] * 1.10 < 64.0:
        edges.append(edges[-1] * 1.10)
    edges.append(64.0)
    return np.array(edges, dtype=float)


E_PT = _make_pt_edges()
E_PRE = np.exp(np.linspace(math.log(8.99), math.log(150.01), 121))
E_Y = np.array([0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4], dtype=float)
E_YT = np.array([0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10], dtype=float)
E_DP = np.array([0.05 * i for i in range(13)] + [3.2], dtype=float)
E_EH = np.array([0.3 * i for i in range(9)], dtype=float)

NB_LO, NB_HI, NB_PT, NB_PRE = 21, 20, 20, 120
NB_Y, NB_YT, NB_DP, NB_EH = 7, 9, 13, 8


def bin_idx(v, edges):
    """bin = (number of edges <= value) - 1; outside the edges gives -1 or n."""
    return np.searchsorted(edges, v, side="right") - 1


def bin_clip(v, edges, n):
    return np.clip(bin_idx(v, edges), 0, n - 1)


# ------------------------------------------------- curve of section 5.1 / row of 5.6.3
def curve_q(x):
    """L(x) = s0 - n0*q1 - c*q2.  The same q1, q2 are the 5.6.3 row [1, -q1, -q2]."""
    xm = np.maximum(x, XL)
    d = np.minimum(x - XL, 0.0)
    return xm + d, 0.5 * xm * xm + XL * d


def curve_L(x, par_iy):
    q1, q2 = curve_q(np.asarray(x, dtype=float))
    return par_iy[0] - par_iy[1] * q1 - par_iy[2] * q2


# ------------------------------------------------------------------ input reader
class NpzReader:
    """Random access into the *stored* (uncompressed) .npy entries of an .npz."""

    def __init__(self, path):
        self.path = path
        self._zf = zipfile.ZipFile(path)
        self.info = {}
        self._f = open(path, "rb")
        for name in self._zf.namelist():
            zi = self._zf.getinfo(name)
            if zi.compress_type != 0:
                raise RuntimeError("entry %s is compressed; random access not supported" % name)
            dstart = zi.header_offset + 30 + len(zi.filename.encode("utf-8")) + len(zi.extra)
            self._f.seek(zi.header_offset)
            lh = self._f.read(30)
            if lh[:4] != b"PK\x03\x04":
                raise RuntimeError("bad local header in %s" % name)
            fnl = struct.unpack("<H", lh[26:28])[0]
            exl = struct.unpack("<H", lh[28:30])[0]
            dstart = zi.header_offset + 30 + fnl + exl
            self._f.seek(dstart)
            hdr = self._f.read(512)
            if hdr[:6] != b"\x93NUMPY":
                raise RuntimeError("bad npy magic in %s" % name)
            major = hdr[6]
            if major == 1:
                hlen = struct.unpack("<H", hdr[8:10])[0]
                hstart = 10
            else:
                hlen = struct.unpack("<I", hdr[8:12])[0]
                hstart = 12
            dic = ast.literal_eval(hdr[hstart:hstart + hlen].decode("latin1"))
            self.info[name[:-4]] = (dstart + hstart + hlen,
                                    np.dtype(dic["descr"]),
                                    tuple(dic["shape"]))

    def n(self, name):
        return self.info[name][2][0]

    def read(self, name, start=None, stop=None):
        off, dt, shape = self.info[name]
        n = shape[0]
        start = 0 if start is None else start
        stop = n if stop is None else stop
        self._f.seek(off + start * dt.itemsize)
        raw = self._f.read((stop - start) * dt.itemsize)
        return np.frombuffer(raw, dtype=dt)

    def read64(self, name, start=None, stop=None):
        return self.read(name, start, stop).astype(np.float64)
