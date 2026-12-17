#!/bin/bash
# T8a U2 driver: 11 concurrent workers, one batch per xargs line, resumable via .done markers.
cd /mnt/c/Users/AhrixMarin/Desktop/otus_program || exit 1
mkdir -p /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/logs /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw
echo "DRIVER_START $(date -Is)" >> /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/driver.log
xargs -P 11 -d '\n' -I@ bash -c '@' < /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/jobs.tsv
echo "DRIVER_END $(date -Is)" >> /mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/driver.log
