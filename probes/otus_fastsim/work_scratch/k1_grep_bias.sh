#!/bin/bash
P=~/hep/pythia8318
grep -rn "bias2Sel|bias2Selection" $P/src/*.cc | head -40
echo "===== ProcessLevel.cc 150-230 ====="
sed -n '150,230p' $P/src/ProcessLevel.cc
