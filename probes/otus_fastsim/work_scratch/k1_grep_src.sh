#!/bin/bash
P=~/hep/pythia8
echo "=== src files with bias2Selection ==="
grep -rln "bias2Selection" $P/src $P/include | head
echo
echo "=== context ==="
grep -rn "bias2Selection" $P/src/*.cc $P/include/Pythia8/*.h | head -40
echo
echo "=== onia 2->1? check ProcessContainer onia setup ==="
grep -rn "isResonance|2to1|nFinal" $P/src/ProcessContainer.cc | head -10
echo
echo "=== weight() usage in SimpleTimeShower or Info ==="
grep -n "weight()" $P/include/Pythia8/Event.h | head -10
