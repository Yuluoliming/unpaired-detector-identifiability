#!/bin/bash
P=~/hep/pythia8318
echo "=== ls ==="; ls $P | head
echo "=== src ==="; ls $P/src 2>/dev/null | head -3
echo "=== grep Onia:all in src ==="
grep -rn "Onia:all(3S1)" $P/src $P/include 2>/dev/null | head -20
echo "=== grep bias2Selection ==="
grep -rn "bias2Selection" $P/src $P/include 2>/dev/null | head -20
