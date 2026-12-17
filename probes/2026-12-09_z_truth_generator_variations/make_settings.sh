#!/bin/bash
# one settings file per sample: the nominal file of ZTG1-r plus exactly one change
P=/mnt/c/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-09_z_truth_generator_variations
N=/mnt/c/Users/AhrixMarin/Desktop/otus_program/task_book/ZTG1r_payload/z_8tev_fast.txt
cd $P; mkdir -p settings; cd settings
cp $N A0.txt
mk() { cp $N "$1.txt"; shift; for l in "$@"; do echo "$l" >> "$(ls -t | head -0)"; done; }
add() { f=$1; shift; cp $N $f.txt; for l in "$@"; do echo "$l" >> $f.txt; done; }
add F1 "TimeShower:alphaEMorder = 0"
add F2 "TimeShower:pTminChgL = 5e-4"
add F3 "TimeShower:MEcorrections = off"
add F4 "TimeShower:QEDshowerByL = off"
add F5 "PartonShowers:model = 2"
add P1 "PDF:pSet = 8"
add P2 "PDF:pSet = 16"
add P3 "PDF:pSet = 20"
add M1 "PartonLevel:MPI = on"
ls -l; for f in *.txt; do echo "--- $f"; diff $N $f; done
