#!/bin/bash
cd /c/Users/AhrixMarin/Desktop/otus_program/legacy/otus_fastsim || exit 2
PY=/mnt/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
LOG=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/boot4.log
wait_mem() {
  for i in $(seq 1 160); do
    free=$(powershell -NoProfile -Command '[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB,0)' | tr -d '\r')
    if [ -n "$free" ] && [ "$free" -ge 12000 ]; then return 0; fi
    sleep 15
  done
  return 1
}
for r in psi2s jpsi ups; do
  DIAG=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/diag_${r}_nominal.npz
  NOM=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_${r}_nominal.json
  if [ ! -f "$DIAG" ] || [ ! -f "$NOM" ]; then echo "SKIP $r missing input" >>"$LOG"; continue; fi
  ok=0
  for attempt in 1 2; do
    wait_mem || echo "WARN $r low memory at attempt $attempt" >>"$LOG"
    echo "START $r attempt=$attempt $(date '+%F %T')" >>"$LOG"
    $PY /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_onia.py --region "$r" --boot-from "$DIAG" --bootstrap-of "$NOM" --merge-into "$NOM" --n-boot 100 --tag nominal >"/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/boot4_${r}_a${attempt}.log" 2>&1
    rc=$?
    echo "EXIT $r attempt=$attempt code=$rc $(date '+%F %T')" >>"$LOG"
    if [ $rc -eq 0 ]; then ok=1; break; fi
    sleep 60
  done
  if [ $ok -ne 1 ]; then echo "BREAK at $r" >>"$LOG"; break; fi
done
echo "DONE $(date '+%F %T')" >>"$LOG"