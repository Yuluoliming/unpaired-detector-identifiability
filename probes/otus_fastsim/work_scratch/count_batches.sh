cd /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/raw
for d in 443_nofsr 443_fsr 100443_nofsr 100443_fsr 553_nofsr 553_fsr; do
  n_csv=$(ls -1 $d/*.csv 2>/dev/null | wc -l)
  n_bat=$(grep -l "^BATCH" $d/logs/*.log 2>/dev/null | wc -l)
  rows=$(cat $d/*.csv 2>/dev/null | wc -l)
  echo "$d csv=$n_csv logs_with_BATCH=$n_bat total_csv_rows=$rows"
done
ls -1 /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/raw/443_nofsr/*.csv | head -3
tail -2 /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/raw/443_nofsr/logs/*.log 2>/dev/null | tail -8