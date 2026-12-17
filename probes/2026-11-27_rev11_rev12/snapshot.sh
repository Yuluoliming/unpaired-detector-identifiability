#!/bin/bash
# Snapshot around the two review tasks of G3-r (REV11 by DeepSeek, REV12 by a Sonnet subagent).
# usage: snapshot.sh <before|after>
# Records: git status and HEAD of the root repository and of otus_fastsim/repo, listings of the root, of studies/
# and of studies/G3-r (which the reviewers only read), the number of files in task_book/, and whether every input
# of the list still has its sha256.
cd "C:/Users/AhrixMarin/Desktop/otus_program" || exit 9
D=probes/2026-11-27_rev11_rev12/$1
if [ -e "$D" ]; then echo "exists already: $D"; exit 1; fi
mkdir -p "$D"
date > "$D/time.txt"
git status --short > "$D/git_root.txt"
git rev-parse HEAD > "$D/head_root.txt"
git status --short > "$D/git_fastsim_repo.txt"
git rev-parse HEAD > "$D/head_fastsim_repo.txt"
ls -la > "$D/ls_root.txt"
ls -la studies > "$D/ls_studies.txt"
find studies/G3-r studies/G3 -type f -printf '%s %T@ %p\n' | sort -k3 > "$D/ls_studies_G3_and_G3-r.txt"
ls task_book | wc -l > "$D/n_task_book.txt"
sha256sum -c task_book/REV11_payload/inputs_sha256.txt > "$D/sha_check.txt" 2>&1
echo "inputs with the sha256 of the list: $(grep -c ': OK$' "$D/sha_check.txt") of $(wc -l < task_book/REV11_payload/inputs_sha256.txt)"
sha256sum task_book/OTUS_PROJECT_REV11_*.md task_book/OTUS_PROJECT_REV12_*.md task_book/REV11_payload/inputs_sha256.txt task_book/REV12_payload/inputs_sha256.txt > "$D/sha_task_books.txt"
touch "$D/marker"
echo "snapshot $1 written: $(cat "$D/time.txt")"
