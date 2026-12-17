#!/bin/bash
# Templates of the held-out lines (Y1S, Y2S, Y3S, psi2S) for every field vector of a fields file, built by
# interp/gi_model.py unchanged.  GPU.  Label: probe; exploratory.
# usage:  bash gt_post_templates.sh smoke     posterior draws, smoke   (gt_fields_post_smoke.npz, keys central draw00; tag _post_<key>)
#         bash gt_post_templates.sh real      posterior draws          (gt_fields_post.npz, all keys;          tag _post_<key>)
#         bash gt_post_templates.sh vars      variants of the solve    (gt_fields.npz, all keys;               tag _var_<key>)
#         bash gt_post_templates.sh jmaps     J/psi pass maps          (gt_fields_jmaps.npz, all keys;         tag _jmap_<key>)
WHAT=$1
ROOT=C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_global_track_rule/interp || exit 1
PY=../../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
mkdir -p post_logs
MODE=real; NAME=post
if [ "$WHAT" = "smoke" ]; then
  MODE=smoke; FIELDS=$ROOT/gt_fields_post_smoke.npz; KEYS="central draw00"
elif [ "$WHAT" = "real" ]; then
  FIELDS=$ROOT/gt_fields_post.npz
elif [ "$WHAT" = "vars" ]; then
  FIELDS=$ROOT/gt_fields.npz; NAME=var
elif [ "$WHAT" = "jmaps" ]; then
  FIELDS=$ROOT/gt_fields_jmaps.npz; NAME=jmap
else
  echo "usage: bash gt_post_templates.sh smoke|real|vars|jmaps"; exit 1
fi
[ -f "$FIELDS" ] || { echo "no fields file $FIELDS"; exit 1; }
[ -n "$KEYS" ] || KEYS=$($PY -B -c "import numpy as np, sys; print(' '.join(np.load(sys.argv[1]).files))" $FIELDS | tr -d '\r')
echo "$(date +%H:%M:%S) $WHAT ; fields $FIELDS ; keys: $KEYS"
for K in $KEYS; do
  for L in Y1S Y2S Y3S psi2S; do
    GI_LINE=$L GI_MODE=$MODE GI_TAG=_${NAME}_$K GI_FIELDS=$FIELDS GI_KEY=$K $PY -B gi_model.py > post_logs/gi_model_${NAME}_${K}_${L}_$MODE.log 2>&1 \
      || { echo "$(date +%H:%M:%S) FAILED key $K line $L (see post_logs)"; exit 1; }
  done
  echo "$(date +%H:%M:%S) $K done"
done
echo "$(date +%H:%M:%S) templates finished"
