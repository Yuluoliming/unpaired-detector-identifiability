#!/bin/bash
cd ~/t4c_work
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot
( /usr/bin/time -f "tmp wall=%e cpu=%U" ./t4c_onia_bias_gen 10000 20261501 /tmp/fs_tmp.csv a 443 $P/set_443_unbiased.txt 0 2>&1 | tail -2; rm -f /tmp/fs_tmp.csv ) &
( /usr/bin/time -f "mntc wall=%e cpu=%U" ./t4c_onia_bias_gen 10000 20261501 /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/fs_mntc.csv b 443 $P/set_443_unbiased.txt 0 2>&1 | tail -2; rm -f /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/fs_mntc.csv ) &
wait
echo done
