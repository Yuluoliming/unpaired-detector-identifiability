#!/bin/bash
# Detach the G3 driver so it survives the pwsh call.
OUT=/mnt/d/otus_program_data/otus_fastsim/priors/fsr_v1
mkdir -p "$OUT/raw/jpsi" "$OUT/raw/psi2s" "$OUT/raw/ups1s" "$OUT/logs"
setsid nohup bash "/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4b_produce.sh" > "$OUT/driver.log" 2>&1 < /dev/null &
sleep 2
echo "driver shell pid=$!"
pgrep -fc "[t]4b_onia_fsr_gen" || true
tail -3 "$OUT/driver.log" 2>/dev/null || true
