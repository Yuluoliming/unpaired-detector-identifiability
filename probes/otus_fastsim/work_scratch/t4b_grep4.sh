#!/bin/bash
P=~/hep/pythia8318
echo "=== doGammaRad assignments ==="
grep -rn "doGammaRad" $P/src $P/include
echo
echo "=== showerQED signature/uses ==="
grep -rn "showerQED" $P/src $P/include | head -30
