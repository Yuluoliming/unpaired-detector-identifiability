#!/bin/bash
set -u
D=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## bias2 ##########"
grep -rn "bias2" $D | head -60
echo
echo "########## PhaseSpace bias section ##########"
grep -rln "bias2Selection" $D
echo
echo "########## Charmonium states ##########"
grep -rn "states(3S1)" $D | head -40
echo
echo "########## Charmonium keys ##########"
grep -rn "<setting name=\"Charmonium:" $D | head -40
echo
echo "########## Bottomonium keys ##########"
grep -rn "<setting name=\"Bottomonium:" $D | head -40
