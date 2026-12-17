#!/bin/bash
cd /c/Users/AhrixMarin/Desktop/otus_program/legacy/otus_fastsim || exit 2
PY=/mnt/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
LOG=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/boot3.log
for r in psi2s jpsi ups; do
  DIAG=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/diag_${r}_nominal.npz
  NOM=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_${r}_nominal.json
  if [ ! -f "$DIAG" ] || [ ! -f "$NOM" ]; then echo "SKIP $r missing input" >>"$LOG"; continue; fi
  echo "START $r $(date '+%F %T')" >>"$LOG"
  $PY /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_onia.py --region "$r" --boot-from "$DIAG" --bootstrap-of "$NOM" --merge-into "$NOM" --n-boot 100 --tag nominal >"/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/boot3_${r}.log" 2>&1
  rc=$?
  echo "EXIT $r code=$rc $(date '+%F %T')" >>"$LOG"
  if [ $rc -ne 0 ]; then echo "BREAK at $r" >>"$LOG"; break; fi
done
echo "DONE $(date '+%F %T')" >>"$LOG"
