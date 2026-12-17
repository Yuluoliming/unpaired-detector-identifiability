#!/bin/bash
D=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## PhaseSpaceCuts.xml 285-360 ##########"
sed -n '285,360p' $D/PhaseSpaceCuts.xml
echo
echo "########## OniaProcesses.xml 120,200 ##########"
sed -n '120,200p' $D/OniaProcesses.xml
echo
echo "########## OniaProcesses.xml 400,430 ##########"
sed -n '400,430p' $D/OniaProcesses.xml
echo
echo "########## OniaProcesses.xml 1,60 ##########"
sed -n '1,60p' $D/OniaProcesses.xml
