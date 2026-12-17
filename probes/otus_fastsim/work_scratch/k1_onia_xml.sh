#!/bin/bash
P=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## Charmonium states(3S1) + O(3S1) + gg2 ##########"
grep -n "states(3S1)" $P/OniaProcesses.xml | head
echo "----"
sed -n '100,215p' $P/OniaProcesses.xml
