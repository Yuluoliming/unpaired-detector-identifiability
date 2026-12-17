#!/bin/bash
# Snapshot around the rerun G3-r.  usage: snapshot.sh <before|after>
# Records: git status and HEAD of the root repository and of otus_fastsim/repo, listings of the root, of
# studies/ and of studies/G3 (the record of the first formal run, which the rerun must not touch), the number
# of files in task_book/, and the sha256 of every input the rerun reads (libraries, payload, task books, task kit).
cd "C:/Users/AhrixMarin/Desktop/otus_program" || exit 9
D=probes/2026-11-27_g3r_sandbox/formal_run/$1
if [ -e "$D" ]; then echo "exists already: $D"; exit 1; fi
mkdir -p "$D"
date > "$D/time.txt"
git status --short > "$D/git_root.txt"
git rev-parse HEAD > "$D/head_root.txt"
git status --short > "$D/git_fastsim_repo.txt"
git rev-parse HEAD > "$D/head_fastsim_repo.txt"
ls -la > "$D/ls_root.txt"
ls -la studies > "$D/ls_studies.txt"
find studies/G3 -type f -printf '%s %T@ %p\n' | sort -k3 > "$D/ls_studies_G3.txt"
ls task_book | wc -l > "$D/n_task_book.txt"
sha256sum task_book/G3_payload/g3fit.py task_book/G3_payload/g3fit2.py task_book/G3_payload/g3fit3.py task_book/G3_payload/g3fit3_gpu.py \
  task_book/G3Fr_payload/g3.py task_book/G3Fr_payload/g3core.py task_book/OTUS_PROJECT_G3R_*_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md \
  src/otus_analysis/taskkit/*.py studies/G3/g3.py studies/G3/g3core.py studies/G3/S1_checks.json studies/G3/S2_pool.json studies/G3/S3_assemble.json > "$D/sha_inputs.txt"
touch "$D/marker"
echo "snapshot $1 written: $(cat "$D/time.txt")"
