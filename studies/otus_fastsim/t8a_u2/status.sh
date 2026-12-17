#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program || exit 1
printf 'procs=%s done=%s csv=%s\n' "$(pgrep -c -f 't8a_fsr_v2_gen [0-9]')" "$(find /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw -name '*.done' | wc -l)" "$(find /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw -name '*.csv' | wc -l)"
du -sh /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw
tail -3 /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/driver.log
