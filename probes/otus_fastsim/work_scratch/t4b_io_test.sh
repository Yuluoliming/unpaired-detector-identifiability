#!/bin/bash
cd ~/t4b_work
mkdir -p /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t4b_io_test
echo "--- write to /mnt/c (5000 events) ---"
/usr/bin/time -f "%e s" ./t4b_onia_fsr_gen 5000 20261501 /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t4b_io_test/c.csv t1 443 1 2>&1 | tail -2
echo "--- write to ~ (5000 events) ---"
/usr/bin/time -f "%e s" ./t4b_onia_fsr_gen 5000 20261502 ~/t4b_work/io_test_wsl.csv t2 443 1 2>&1 | tail -2
echo "--- write to /mnt/c again, 20000 events for rate ---"
/usr/bin/time -f "%e s" ./t4b_onia_fsr_gen 20000 20261503 /mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t4b_io_test/d.csv t3 443 1 2>&1 | tail -2
echo "--- write to ~ again, 20000 events for rate ---"
/usr/bin/time -f "%e s" ./t4b_onia_fsr_gen 20000 20261504 ~/t4b_work/io_test_wsl2.csv t4 443 1 2>&1 | tail -2
