#!/bin/bash
cd /c/Users/AhrixMarin/Desktop/otus_program/legacy/otus_fastsim || exit 2
PY=/mnt/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
waitmem() {
  local need=$1
  for i in $(seq 1 240); do
    f=$(powershell -NoProfile -ExecutionPolicy Bypass -File /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/freecommit.ps1 | tr -d '\r')
    echo "$(date +%H:%M:%S) freeCommit=$f need=$need"
    case "$f" in
      ''|*[!0-9.]*) echo "bad value, retry"; sleep 30; continue;;
    esac
    if awk -v a="$f" -v b="$need" 'BEGIN{exit !(a>b)}'; then return 0; fi
    sleep 20
  done
  echo "waitmem timeout"; return 1
}
echo "STEP ups-bootstrap"
waitmem 8 || exit 3
$PY -u /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_onia.py --region ups \
  --boot-from /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/diag_ups_nominal.npz \
  --bootstrap-of /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_ups_nominal.json \
  --merge-into /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_ups_nominal.json \
  --n-boot 100 --tag nominal > /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/boot8_ups.log 2>&1
echo "ups rc=$?"
echo "STEP z-resume"
waitmem 8 || exit 3
$PY -u /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_z.py --resume --central-only \
  > /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/zresume.log 2>&1
echo "zresume rc=$?"
echo "STEP z-boot"
waitmem 6 || exit 3
$PY -u /mnt/c/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_z.py --boot-only --resume \
  > /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/zboot.log 2>&1
echo "zboot rc=$?"
echo DONE
