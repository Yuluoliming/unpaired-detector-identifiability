#!/bin/bash
D=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## 2->1 mentions in OniaProcesses ##########"
grep -n "2 &rarr; 1" $D/OniaProcesses.xml | head -40
echo
echo "########## process list (fvec names) ##########"
grep -n "^<fvec name=" $D/OniaProcesses.xml | head -80
echo
echo "########## HadronLevel QED lines ##########"
grep -n "HadronLevel:QED" $D/*.xml | head
echo
echo "########## weight related in EventInformation ##########"
grep -rn "weightSum|sigmaGen" $D/EventInformation.xml | head -20
