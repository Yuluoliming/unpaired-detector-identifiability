#!/bin/bash
S=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/settings
echo "--- settings files ---"; ls -l $S
echo "--- tail 443 ---"; tail -6 $S/set_443_pow2_ref6.txt
echo "--- run 500 ---"
cd /home/ahrixmarin/t4c_work
./t4c_onia_bias_gen 500 20261501 /tmp/t4c_test443.csv test443 443 $S/set_443_pow2_ref6.txt 0 2>&1 | tail -4
echo "--- csv ---"; head -2 /tmp/t4c_test443.csv; wc -l /tmp/t4c_test443.csv