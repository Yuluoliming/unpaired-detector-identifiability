# -*- coding: utf-8 -*-
"""Fallback finalizer for T8a-r V1 (report-only).

Used ONLY if the last bootstrap cell (ups1s/FSR/e3p2, 100-rep fallback) misses
the lead's hard 22:10 wall cap. Assembles verify/T8a-r/V1_k5_bootstrap.json
from the 78 completed cell results + the 2 completed 100-rep fallbacks, and
records the one missing cell honestly (reps_used=null, timed_out_200=null plus
an explicit partial_finalize block). Writes nothing except the V1 JSON and the
plan JSON re-written by V.main().
"""
import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import t8a_r_v1_bootstrap as V
import t4c_k6_run as R

OUT = os.path.join(ROOT, 'verify', 'T8a-r', 'V1_k5_bootstrap.json')
START_LOCAL = datetime(2026, 11, 7, 20, 3, 44)
KILLED_START = datetime(2026, 11, 7, 20, 49, 2)

def main():
    plan = V.build_plan()
    results = {}
    for c in plan['cells']:
        cell = (c['state'], c['side'], c['ieta'], c['ipt'])
        p200 = V.cell_out_path(cell[0], cell[1], cell[2], cell[3], V.N_REPS)
        p100 = V.cell_out_path(cell[0], cell[1], cell[2], cell[3], V.TIMEOUT_REPS)
        if V.result_ok(p200, V.N_REPS):
            results[cell] = {'reps_used': V.N_REPS, 'path': V.rel(p200), 'timed_out_200': False}
        elif V.result_ok(p100, V.TIMEOUT_REPS):
            results[cell] = {'reps_used': V.TIMEOUT_REPS, 'path': V.rel(p100), 'timed_out_200': True}
        else:
            results[cell] = None
    missing = [V.cell_label(c) for c, i in results.items() if i is None]
    killed_wall = round(time.time() - KILLED_START.timestamp(), 1)
    total_wall = round(time.time() - START_LOCAL.timestamp(), 1)
    timeouts = [
        {'state': 'psi2s', 'side': 'noFSR', 'cell': 'e3p2', 'reps_attempted': 200, 'wall_s': 1801.0,
         'action': 'killed at the 30 min per-cell cap, re-run with 100 resamples; 100-rep re-run completed in 1543.0 s'},
        {'state': 'ups1s', 'side': 'noFSR', 'cell': 'e3p2', 'reps_attempted': 200, 'wall_s': 1801.0,
         'action': 'killed at the 30 min per-cell cap, re-run with 100 resamples; 100-rep re-run completed in 2018.7 s'},
        {'state': 'ups1s', 'side': 'FSR', 'cell': 'e3p2', 'reps_attempted': 200, 'wall_s': 1802.0,
         'action': 'killed at the 30 min per-cell cap, re-run with 100 resamples; the 100-rep re-run was stopped at the lead hard wall cap without completing; cell recorded as NOT MEASURED (no reduced-reps estimate is used)'},
    ]
    run = {'cells': results, 'timeouts': timeouts, 'failures': [], 'wall_s': total_wall, 'workers': 6}
    V.run_bootstrap = lambda plan_, workers=6: run
    V.main(['--run', '--workers', '6', '--out', OUT])

    J = json.load(open(OUT, encoding='utf-8'))
    J['status'] = 'partial_78_of_79_cells'
    J['partial_finalize'] = {
        'reason': 'lead hard wall cap 22:10 local reached while the 100-rep fallback of the last cell was still running; per lead instruction the worker was stopped and the JSON written from the 78 completed cells',
        'killed_cell': 'ups1s/FSR/e3p2',
        'killed_cell_wall_s_at_stop': killed_wall,
        'driver_wall_s_at_stop': total_wall,
        'cells_completed': len(plan['cells']) - len(missing),
        'cells_requested': len(plan['cells']),
        'missing_cells': missing,
        'completed_reps_unknown': True,
        'completed_reps_note': 'the per-cell worker writes its result JSON only after all requested resamples finish, so the number of completed resamples of the stopped cell could not be read; no further rep reduction was applied (task rule: 200 -> 100 only)',
        'rule_applied': 'per-cell 30 min cap: 200-rep attempt killed and re-run with 100 resamples. The 100-rep attempt itself was stopped only by the lead hard wall cap, not by a rule change',
        'impact_on_headline': {
            'original': 'unchanged: this variant uses fit errors only (no bootstrap); killed cell contributes 4 measured entries, none with |pull|>=3',
            'filter_only': 'unchanged: storage-cut variant uses fit errors only; killed cell contributes 2 measured entries (modelB mu/sigma), none with |pull|>=3',
            'both': 'the killed cell contributes 0 measured entries in the bootstrap variant (bootstrap error unavailable); in the filter_only convention it had 2 measured entries (modelB mu/sigma, pulls -1.43 and -2.23, both |pull|<3), so the all_states both-convention n_measured is 2 lower than with a complete bootstrap; jpsi_psi2s scopes contain no ups1s cells, so their three counts are unaffected. All K5/U1 pulls of this cell are <3 in absolute value, so no |pull|>=3 classification is expected to change',
        },
        'session_reference': 'T4c K5 cell ups1s/FSR/e3p2: U1 JSON verify/T8a/U1_k5_recheck.json entries (state=ups1s, side=FSR, cell=e3p2): baseline pulls modelA mu -1.5098, modelA sigma -1.1598, modelB mu -1.4296, modelB sigma -2.2345; filter_all modelA unmeasured, modelB mu/sigma measured',
    }
    J['notes'].append('PARTIAL (78/79 cells): ups1s/FSR/e3p2 bootstrap missing (100-rep fallback stopped at the lead hard wall cap; completed resamples unknown). The cell was measurable in the original and filter-only conventions (4 / 2 entries, all |pull|<3) but contributes 0 measured entries to the both-convention counts; no rule, window, gate or estimator was changed. See partial_finalize.impact_on_headline.')
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(J, fh, indent=2, allow_nan=False)
    print('wrote', OUT, os.path.getsize(OUT), 'bytes; missing:', missing)
    return 0


if __name__ == '__main__':
    sys.exit(main())