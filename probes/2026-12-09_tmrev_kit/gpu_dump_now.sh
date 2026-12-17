#!/bin/bash
# The steps of gpu_queue_7.sh run earlier (2026-12-09, Fable): the dump of the kit for the second implementation of the
# template chain, started as soon as queue 4's template step has released the GPU (its fits are CPU only).
# Queues 5 and 6 hold themselves back while the GPU memory in use is above 3000 MiB.
#   1  smoke dump (first chunks of every line)     2  full dump (four lines; compares with the stored gi_<line>_p1.npz)
#   3  hashes of the inputs                        4  the from-SPEC sandbox implementation on the smoke kit and on the full kit (CPU)
# Known answer (written before the run, unchanged from gpu_queue_7.sh): KD1  the reference histograms of N and Nnp made in
#   the dump equal the stored gi_<line>_p1.npz ones to 1e-9 of the largest bin for every line.
# Known answer for step 4 (written before the run): KS1  the sandbox implementation written from the SPEC agrees with the
#   reference in every bin of every variant of every line to 1e-9 relative (0 bins over), on the smoke kit and on the full kit,
#   and its self-checks C1 to C8 hold.
cd /c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_tmrev_kit || exit 1
PY=../../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=gpu_queue_7.log
TPL=../2026-12-09_global_track_rule/gt_post_templates_jmaps.log
say() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
until grep -q "templates finished\|FAILED" $TPL 2>/dev/null; do sleep 10; done
say "1 smoke dump (GPU in use before the start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d '\r'))"
$PY -B dump_kit.py --smoke > dump_smoke.log 2>&1; R=$?
say "   exit $R ; $(tail -5 dump_smoke.log | tr '\n' '|' | cut -c1-500)"
if [ $R -ne 0 ]; then say "   smoke dump failed: stopping"; say "dump finished"; exit 1; fi
say "2 full dump"
$PY -B dump_kit.py > dump_full.log 2>&1; R=$?
say "   exit $R ; $(tail -6 dump_full.log | tr '\n' '|' | cut -c1-600)"
if [ $R -ne 0 ]; then say "   full dump failed: stopping"; say "dump finished"; exit 1; fi
say "3 hashes"
$PY -B make_hashes.py > make_hashes.log 2>&1; say "   exit $? ; $(tail -3 make_hashes.log | tr '\n' '|' | cut -c1-300)"
say "4 sandbox implementation from the SPEC, smoke kit (CPU)"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4
$PY -B tmrev_impl_fable.py --inputs D:/otus_program_data/tmrev_kit/smoke/inputs --out D:/otus_program_data/tmrev_ref/sandbox_from_spec/smoke > sandbox_smoke.log 2>&1; say "   exit $?"
$PY -B compare.py --ref D:/otus_program_data/tmrev_ref/smoke/reference --out D:/otus_program_data/tmrev_ref/sandbox_from_spec/smoke --summary sandbox_compare_smoke.json > sandbox_compare_smoke.log 2>&1; say "   compare exit $?"
say "4 sandbox implementation from the SPEC, full kit (CPU)"
$PY -B tmrev_impl_fable.py --inputs D:/otus_program_data/tmrev_kit/inputs --out D:/otus_program_data/tmrev_ref/sandbox_from_spec/full > sandbox_full.log 2>&1; say "   exit $?"
$PY -B compare.py --ref D:/otus_program_data/tmrev_ref/reference --out D:/otus_program_data/tmrev_ref/sandbox_from_spec/full --summary sandbox_compare_full.json > sandbox_compare_full.log 2>&1; say "   compare exit $?"
say "dump finished"
