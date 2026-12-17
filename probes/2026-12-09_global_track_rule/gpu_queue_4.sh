#!/bin/bash
# Fourth GPU queue of 2026-12-09 (probe): the alternative pass maps of the J/psi model carried through the chain.
#   0  wait for queue 3 to finish
#   1  smoke: KM1 (the replacement with the main map reproduces main_n2.0), then the three maps on the smoke pools
#   2  full size: table, wide, share (KM2 is checked inside each run before its solve)
#   2b the Z model's mass raised by 10 MeV (gt_run_ztruth.py): smoke with shift 0 (KZT1) and 10, then full size
#   3  collect the fields (main_n2p0, jnopass, jtable, jwide, jshare, ztruth10) into gt_fields_jmaps.npz
#   4  templates of the held-out lines for the six keys; fits on the CPU
# Known answer of step 4 (written before any run): KF1 of gt_post_fit.py (main_n2p0 rebuilt reproduces phase B), and
#   KF2: the key jnopass gives the shifts of section 12 of the NOTE for the Upsilon's combined delta (-0.360 with all
#   same-sign pairs, -0.375 with the rule on both signs) within 0.005.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_4.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
wait_gpu() { n=0; while [ $n -lt 2 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); if [ "$u" -lt 3000 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
passed() { $PY -B -c "import json, sys; t = json.load(open(sys.argv[1], encoding='utf-8'))['tests']; print(int(all(bool(t[k].get('pass', True)) for k in sys.argv[2:])))" "$@" 2>/dev/null | tr -d '\r'; }
say "queue 4 started; waits for queue 3"
until grep -q "queue 3 finished" gpu_queue_3.log 2>/dev/null; do sleep 30; done
wait_gpu
say "1 smoke, main map (KM1)"
rm -f gt_run_jmaps_main_smoke.json
NC_SMOKE=1 GT_JM=main $PY -B gt_run_jmaps.py > gt_run_jmaps_main_smoke.log 2>&1; say "   exit $? ; $(grep '^tests' gt_run_jmaps_main_smoke.log | cut -c1-400)"
if [ "$(passed gt_run_jmaps_main_smoke.json KM1)" != "1" ]; then say "   KM1 did not pass: stopping"; say "queue 4 finished"; exit 1; fi
for W in table wide share; do
  wait_gpu
  say "1 smoke, map $W"
  NC_SMOKE=1 GT_JM=$W $PY -B gt_run_jmaps.py > gt_run_jmaps_${W}_smoke.log 2>&1; R=$?; say "   exit $R ; $(grep '^map' gt_run_jmaps_${W}_smoke.log | cut -c1-300)"
  if [ $R -ne 0 ] || [ ! -f gt_run_jmaps_${W}_smoke.json ]; then say "   smoke of $W failed: stopping"; say "queue 4 finished"; exit 1; fi
done
OK=1
for W in table wide share; do
  wait_gpu
  say "2 full size, map $W"
  GT_JM=$W $PY -B gt_run_jmaps.py > gt_run_jmaps_${W}.log 2>&1; R=$?
  say "   exit $R ; $(grep '^KM2' gt_run_jmaps_${W}.log | cut -c1-260)"
  say "   $(grep '^map' gt_run_jmaps_${W}.log | cut -c1-300)"
  if [ $R -ne 0 ] || [ ! -f gt_fields_jm_${W}.npz ]; then say "   full run of $W failed"; OK=0; fi
done
if [ $OK -ne 1 ]; then say "   a full run failed: no templates"; say "queue 4 finished"; exit 1; fi
ZT=0
wait_gpu
say "2b smoke, Z truth shift 0 (KZT1)"
rm -f gt_run_ztruth_0_smoke.json
NC_SMOKE=1 GT_ZT_MEV=0 $PY -B gt_run_ztruth.py > gt_run_ztruth_0_smoke.log 2>&1; say "   exit $? ; $(grep '^tests' gt_run_ztruth_0_smoke.log | cut -c1-300)"
if [ "$(passed gt_run_ztruth_0_smoke.json KZT1)" = "1" ]; then
  wait_gpu
  say "2b smoke, Z truth +10 MeV"
  rm -f gt_run_ztruth_10_smoke.json
  NC_SMOKE=1 GT_ZT_MEV=10 $PY -B gt_run_ztruth.py > gt_run_ztruth_10_smoke.log 2>&1; say "   exit $? ; $(grep '^tests' gt_run_ztruth_10_smoke.log | cut -c1-400)"
  if [ "$(passed gt_run_ztruth_10_smoke.json KZT2)" = "1" ]; then
    wait_gpu
    say "2b full size, Z truth +10 MeV"
    rm -f gt_run_ztruth_10.json
    GT_ZT_MEV=10 $PY -B gt_run_ztruth.py > gt_run_ztruth_10.log 2>&1; R=$?
    say "   exit $R ; $(grep '^Z truth' gt_run_ztruth_10.log | cut -c1-300)"
    say "   $(grep '^tests' gt_run_ztruth_10.log | cut -c1-500)"
    if [ $R -eq 0 ] && [ "$(passed gt_run_ztruth_10.json KZT2)" = "1" ] && [ -f gt_fields_zt_10.npz ]; then ZT=1; else say "   the Z-truth run failed or KZT2 did not pass: its fields are left out"; fi
  else
    say "   KZT2 did not pass on the smoke pools: the full run is not started"
  fi
else
  say "   KZT1 did not pass: the Z-truth runs are skipped"
fi
say "3 collect the fields (Z truth included: $ZT)"
ZT=$ZT $PY -B -c "
import numpy as np
out = {'main_n2p0': np.load('gt_fields.npz')['main_n2p0'], 'jnopass': np.load('gt_fields_jw.npz')['jnopass']}
for w in ('table', 'wide', 'share'):
    out['j' + w] = np.load('gt_fields_jm_%s.npz' % w)['j' + w]
import os
if os.environ.get('ZT') == '1':
    out['ztruth10'] = np.load('gt_fields_zt_10.npz')['ztruth10']
np.savez('gt_fields_jmaps.npz', **out)
print({k: v.shape for k, v in out.items()})
" >> $LOG 2>&1
wait_gpu
say "4 templates for the keys of gt_fields_jmaps.npz"
bash gt_post_templates.sh jmaps > gt_post_templates_jmaps.log 2>&1; R=$?; say "   exit $R ; $(tail -1 gt_post_templates_jmaps.log)"
if [ $R -eq 0 ]; then
  GT_POST_NAME=jmap GT_POST_FIELDS=gt_fields_jmaps.npz NI_WORKERS=6 $PY -B gt_post_fit.py > gt_jmap_fit.log 2>&1; say "   fits exit $? ; $(tail -1 gt_jmap_fit.log)"
fi
say "queue 4 finished"
