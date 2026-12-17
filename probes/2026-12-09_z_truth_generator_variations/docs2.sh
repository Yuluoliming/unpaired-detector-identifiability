#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
sed -n 240,262p $X/TimelikeShowers.xml
echo ====; sed -n 292,305p $X/TimelikeShowers.xml
echo ====; sed -n 655,735p $X/TimelikeShowers.xml
echo ====; sed -n 1040,1075p $X/TimelikeShowers.xml
