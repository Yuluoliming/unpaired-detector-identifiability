#!/bin/bash
X=~/hep/pythia8/share/Pythia8/xmldoc
echo "=== TimeShower:gammaModeHad ==="
grep -n -B2 -A16 'name="TimeShower:gammaModeHad"' $X/TimelikeShowers.xml
echo
echo "=== TimeShower:QEDshowerByL ==="
grep -n -B2 -A10 'name="TimeShower:QEDshowerByL"' $X/TimelikeShowers.xml
echo
echo "=== other gammaMode keys ==="
grep -n 'name="TimeShower:gammaMode[^"]*"' $X/TimelikeShowers.xml
