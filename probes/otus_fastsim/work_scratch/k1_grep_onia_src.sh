#!/bin/bash
P=~/hep/pythia8318
echo "=== files mentioning Onia:all ==="
grep -rln "Onia:all" $P/src $P/include | head
echo "=== occurrences ==="
grep -rn "Onia:all" $P/src $P/include | head -30
echo "=== states(3S1) handling ==="
grep -rn "states(3S1)" $P/src $P/include | head -40
