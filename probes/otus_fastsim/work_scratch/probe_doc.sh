#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
echo "=== PhaseSpaceCuts.xml 283-340"; sed -n '283,340p' $X/PhaseSpaceCuts.xml
echo "=== MasterSwitches.xml 180-186"; sed -n '180,186p' $X/MasterSwitches.xml
