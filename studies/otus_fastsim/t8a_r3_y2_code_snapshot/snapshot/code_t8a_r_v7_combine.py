# -*- coding: utf-8 -*-
"""Concatenate an E-chain npz with an E-bkg npz into one fit-ready chain."""
import argparse
import os

import numpy as np

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--bkg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--region', required=True)
    args = ap.parse_args()
    base = np.load(os.path.join(PROJECT, args.base))
    bkg = np.load(os.path.join(PROJECT, args.bkg))
    gb = np.concatenate([base['global_bin'], bkg['global_bin']]).astype(np.int32)
    ei = np.concatenate([base['event_index'], bkg['event_index']]).astype(np.int64)
    w = np.concatenate([base['weight'], bkg['weight']]).astype(np.float64)
    dest = os.path.join(PROJECT, args.out)
    np.savez(dest, global_bin=gb, event_index=ei, weight=w,
             region=np.array(args.region))
    print(dest, 'entries', gb.size, 'sumw', float(w.sum()), 'max ei', int(ei.max()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())