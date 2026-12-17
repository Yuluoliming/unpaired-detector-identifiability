#!/bin/bash
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program || exit 1
for s in jpsi psi2s ups1s jpsi_bias psi2s_bias ups1s_bias jpsi_nompi z; do
  printf '%-11s done=%s csv=%s\n' "$s" "$(find /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw/$s -name '*.done' 2>/dev/null | wc -l)" "$(find /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw/$s -name '*.csv' 2>/dev/null | wc -l)"
done
