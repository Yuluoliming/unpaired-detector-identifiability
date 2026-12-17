#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
sed -n 15,55p $X/VinciaEW.xml
echo =====PDF; grep -n -i "cteq6l1\|NNPDF23_nnlo\|NNPDF31_nnlo\|NNPDF23_nlo\|PDF:pSet" $X/PartonDistributions.xml | head -60
