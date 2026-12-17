#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
grep -n 'name="Vincia:\(ewMode\|modeQED\|ewMode\|doQED\|doFSR\|doISR\|interleaveResDec\|kineMapEW\)\|name="Vincia:.*QED\|name="Vincia:.*EW' $X/Vincia*.xml | head -30
echo; grep -n -i "qed" $X/Vincia.xml | head -40
