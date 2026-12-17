# -*- coding: utf-8 -*-
"""Above-steps mass histograms of the three Upsilon samples (2026-12-01)."""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
COLS = 16
STATES = [('1S', r'D:\otus_program_data\UPS1S'), ('2S', r'D:\otus_program_data\UPS2S'),
          ('3S', r'D:\otus_program_data\UPS3S')]
EDGES = np.arange(8.90, 10.9001, 0.005)


def main():
    out = {'edges': EDGES.tolist(), 'states': {}}
    for tag, folder in STATES:
        paths = sorted(glob.glob(os.path.join(folder, 'hi_*.bin'))) + sorted(glob.glob(os.path.join(folder, 'lo_*.bin')))
        h = np.zeros(len(EDGES) - 1)
        n_rows = 0
        for p in paths:
            v = np.fromfile(p, dtype=np.float32).reshape(-1, COLS)
            n_rows += v.shape[0]
            soft = np.minimum(v[:, 3], v[:, 7])
            hard = np.maximum(v[:, 3], v[:, 7])
            keep = (soft >= 8.0) & (hard >= 13.0)
            h += np.histogram(v[keep, 0], bins=EDGES)[0]
        out['states'][tag] = {'files': len(paths), 'rows': int(n_rows), 'hist': h.tolist()}
        print(tag, 'files', len(paths), 'rows', n_rows, 'above steps in range', int(h.sum()), flush=True)
    json.dump(out, open(os.path.join(HERE, 'ups_model_hist.json'), 'w'), indent=0)
    print('wrote ups_model_hist.json')


if __name__ == '__main__':
    main()