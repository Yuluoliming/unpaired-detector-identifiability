#!/usr/bin/env bash
# GPU queue of 2026-12-09 after the validation worlds (probe).  One GPU job at a time; each step waits until the
# GPU is free (less than 3000 MiB in use, seen twice 20 s apart).
# Steps: 1 input dump of the fine-grid solve for its second implementation (FGREV1 kit)
#        2 J/psi model without its pass weight: KJ2 (smoke), smoke of the variant, KJ1 at full size, the variant
#        3 templates of the six lines with the variant's fields (tag _jw), then the spectrum fits on the CPU
#        4 charge rows in the chain, phase 2 (the sub-agent's guarded script)
# Gates (written before the run): step 2 stops at the first failing known answer; step 3 runs only if step 2
# finished; step 4 runs in any case.
ROOT=/c/Users/AhrixMarin/Desktop/otus_program
PY=$ROOT/.venv/Scripts/python.exe
GT=$ROOT/probes/2026-12-09_global_track_rule
LOG=$GT/gpu_queue_after_worlds.log
export PYTHONIOENCODING=utf-8
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'; }
wait_free() { n=0; while [ $n -lt 2 ]; do if [ "$(used)" -lt 3000 ]; then n=$((n + 1)); else n=0; fi; sleep 20; done; }
stamp() { echo "$(date '+%H:%M:%S') $*" >> "$LOG"; }
ok() { "$PY" -B -c "import json,sys; J=json.load(open(sys.argv[1],encoding='utf-8')); o=J
for k in sys.argv[2].split('.'): o=o[k]
sys.exit(0 if o is True else 1)" "$1" "$2"; }

stamp "queue started; GPU memory in use $(used) MiB"
wait_free
stamp "1 FGREV1 full dump"
cd "$ROOT" && "$PY" -B probes/2026-12-09_fgrev1_kit/dump_inputs.py > probes/2026-12-09_fgrev1_kit/dump_full.log 2>&1
stamp "   exit $?"

step2=0
wait_free
stamp "2a KJ2 (smoke): the patch removes the pass weight and nothing else"
cd "$GT" && NC_SMOKE=1 "$PY" -B gt_run_jweight_check.py > gt_run_jweight_check_smoke.log 2>&1
if ok gt_run_jweight_check_smoke.json KJ2.pass; then
  stamp "   KJ2 pass"
  wait_free
  stamp "2b smoke of the variant"
  NC_SMOKE=1 "$PY" -B gt_run_jweight.py > gt_run_jweight_smoke.log 2>&1
  r=$?; stamp "   exit $r"
  if [ $r -eq 0 ]; then
    wait_free
    stamp "2c KJ1 at full size: the wrapper with the patch off against main_n2.0"
    GT_JW_PATCH=0 "$PY" -B gt_run_jweight.py > gt_run_jweight_patch_off.log 2>&1
    if ok gt_run_jweight_patch_off.json tests.KJ1.pass; then
      stamp "   KJ1 pass"
      wait_free
      stamp "2d the variant at full size"
      "$PY" -B gt_run_jweight.py > gt_run_jweight.log 2>&1
      r=$?; stamp "   exit $r"
      [ $r -eq 0 ] && step2=1
    else
      stamp "   KJ1 did not pass: the variant is not run"
    fi
  fi
else
  stamp "   KJ2 did not pass: the variant is not run"
fi

if [ $step2 -eq 1 ]; then
  cd "$GT/interp"
  for L in Y1S Y2S Y3S Jpsi psi2S Z; do
    wait_free
    stamp "3 templates of $L with the variant's fields"
    GI_LINE=$L GI_MODE=real GI_TAG=_jw GI_FIELDS="C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule/gt_fields_jw.npz" GI_KEY=jnopass \
      "$PY" -B gi_model.py > gi_model_jw_$L.log 2>&1
    stamp "   exit $?"
  done
  stamp "3 spectrum fits with the variant's templates (CPU, in the background)"
  ( CUDA_VISIBLE_DEVICES=-1 GI_TAG=_jw NI_WORKERS=6 nice -n 10 "$PY" -B gi_fit.py > gi_fit_jw.log 2>&1; stamp "   fits exit $?" ) &
fi

wait_free
stamp "4 charge rows in the chain, phase 2"
cd "$ROOT/probes/2026-12-09_charge_rows_in_the_chain" && bash run_phase2.sh > run_phase2.out 2>&1
stamp "   exit $?"
wait
stamp "queue finished"
