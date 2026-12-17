#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program || exit 1
date
find /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw -name '*.done' -printf '%TH:%TM:%TS %p\n' | sort | tail -12
echo "--- load ---"
uptime
echo "--- top cpu ---"
ps -eo pcpu,comm --sort=-pcpu | head -16
