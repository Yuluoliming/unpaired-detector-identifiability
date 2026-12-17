#!/bin/bash
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_z_truth_generator_variations
PY=/c/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY -B -c "import ztv_read as R; R.build_state(); print('state built')" > logs/read_state.log 2>&1
FILES=(/d/otus_program_data/ZTG1-r/part_*.bin)
echo "${#FILES[@]} reference files" >> logs/read_ref.log
for k in 0 1 2 3 4 5; do
  SUB=(); for i in "${!FILES[@]}"; do [ $((i % 6)) -eq $k ] && SUB+=("${FILES[$i]}"); done
  $PY -B ztv_read.py perfile/REF REF "${SUB[@]}" > logs/read_ref_$k.log 2>&1 &
done
wait
touch read_ref.done
