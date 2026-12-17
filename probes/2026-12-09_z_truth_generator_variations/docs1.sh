#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
echo "== TimeShower names"; grep -n 'name="TimeShower:\(alphaEMorder\|pTminChgL\|QEDshowerByL\|QEDshowerByQ\|QEDshowerByGamma\|MEcorrections\|MEafterFirst\|phiPolAsym\|alphaEMmode\|pTminChgQ\|nGammaToLepton\)' $X/TimelikeShowers.xml
echo "== MEcorr"; grep -n -i 'MEcorrections\|MEafterFirst' $X/TimelikeShowers.xml | head
echo "== Vincia files"; ls $X | grep -i vincia
echo "== model"; grep -n 'PartonShowers:model' $X/*.xml | head -5
