#!/bin/bash
# GPU part of the rows "J/psi spectrum weight" and "event selection" (probe).  Run through the lock:
#   bash /d/otus_program_data/probe_cache/locks/gpu_lock.sh bash rs_queue.sh ; bash rs_fits.sh
#   1  smoke pools: main (KR1_smoke), swindex, evg2 (wiring)
#   2  full pools: main (KR1), swindex, swcurv, swnorm, swindexminus, evg2, evz, evj
#   3  fields for the templates: main_n2p0 (gt_fields.npz), swindex, swcurv, swnorm, evg2 -> rs_fields_for_templates.npz
#   4  templates (interp/gi_model.py unchanged): the four held-out lines for every key; Jpsi and Z too for evg2
HERE=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_section9_rows
GT=/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule
FIELDS=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-10_section9_rows/rs_fields_for_templates.npz
cd $HERE || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=rs_queue.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
passed() { $PY -B -c "import json, sys; t = json.load(open(sys.argv[1], encoding='utf-8'))['tests']; print(int(all(bool(t[k].get('pass', False)) for k in sys.argv[2:])))" "$@" 2>/dev/null | tr -d '\r'; }
say "queue started ; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
rm -f rs_run_smoke.json rs_fields_smoke.npz
NC_SMOKE=1 RS_RUNS=main,swindex,evg2 $PY -B rs_solve.py > rs_solve_smoke.log 2>&1; R=$?; say "1 smoke: exit $R ; $(grep '^KR1' rs_solve_smoke.log | cut -c1-300)"
if [ $R -ne 0 ] || [ "$(passed rs_run_smoke.json KR1_smoke)" != "1" ]; then say "   the smoke failed or KR1_smoke did not pass: stopping"; say "queue finished"; exit 1; fi
RS_RUNS=main $PY -B rs_solve.py > rs_solve_main.log 2>&1; R=$?; say "2 full, main: exit $R ; $(grep '^KR1' rs_solve_main.log | cut -c1-300)"
if [ $R -ne 0 ] || [ "$(passed rs_run.json KR1)" != "1" ]; then say "   KR1 did not pass at full size: stopping"; say "queue finished"; exit 1; fi
RS_RUNS=swindex,swcurv,swnorm,swindexminus,evg2,evz,evj $PY -B rs_solve.py > rs_solve_variants.log 2>&1; R=$?
say "2 full, variants: exit $R"
grep "full step at the end point" rs_solve_variants.log | cut -c1-260 >> $LOG
if [ $R -ne 0 ]; then say "   a variant failed: no templates"; say "queue finished"; exit 1; fi
$PY -B -c "
import numpy as np
z = np.load('rs_fields.npz')
out = {'main_n2p0': np.load(r'$GT'.replace('/c/', 'C:/') + '/gt_fields.npz')['main_n2p0']}
for k in ('swindex', 'swcurv', 'swnorm', 'evg2'):
    out[k] = z[k]
np.savez(r'$FIELDS', **out)
print({k: v.shape for k, v in out.items()}, 'main of this driver against gt_fields: largest difference', float(np.max(np.abs(z['main'] - out['main_n2p0']))))
" >> $LOG 2>&1
say "3 fields collected"
cd $GT/interp || exit 1
PYI=../../../.venv/Scripts/python.exe
mkdir -p post_logs
for K in main_n2p0 swindex swcurv swnorm evg2; do
  LINES="Y1S Y2S Y3S psi2S"; [ "$K" = "evg2" ] && LINES="Y1S Y2S Y3S psi2S Jpsi Z"
  for L in $LINES; do
    GI_LINE=$L GI_MODE=real GI_TAG=_rs_$K GI_FIELDS=$FIELDS GI_KEY=$K $PYI -B gi_model.py > post_logs/gi_model_rs_${K}_${L}_real.log 2>&1 \
      || { cd $HERE; say "4 templates FAILED key $K line $L (see interp/post_logs)"; say "queue finished"; exit 1; }
  done
done
cd $HERE
say "4 templates done"
say "GPU part finished"
