#!/bin/bash
P=~/hep/pythia8318
echo "########## ProcessLevel.cc 150-215 ##########"
sed -n '150,215p' $P/src/ProcessLevel.cc
echo
echo "########## PhaseSpace.cc 180-260 ##########"
sed -n '180,260p' $P/src/PhaseSpace.cc
echo
echo "########## grep canBias2Sel in PhaseSpace.cc ##########"
grep -n "canBias2Sel|bias2SelPow|bias2SelRef" $P/src/PhaseSpace.cc | head -30
