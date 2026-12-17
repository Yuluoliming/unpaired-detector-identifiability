#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
grep -n 'Charmonium:states(3S1)' $X/OniaProcesses.xml | head -8
echo ---
grep -n 'Bottomonium:states(3S1)' $X/OniaProcesses.xml | head -8
echo ---
grep -n 'Onia:all' $X/OniaProcesses.xml | head -8
echo ---
grep -n 'HadronLevel:QED' $X/MasterSwitches.xml | head -3
echo ---
grep -n 'same length' $X/OniaProcesses.xml | head -5
echo ---
sed -n '143,160p' $X/OniaProcesses.xml
