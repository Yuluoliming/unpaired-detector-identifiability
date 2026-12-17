#!/bin/bash
P=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## Bottomonium 3S1 pvec defaults ##########"
grep -n -A3 'pvec name="Bottomonium:O(3S1)\[3S1(1)\]"|pvec name="Bottomonium:O(3S1)\[3S1(8)\]"|pvec name="Bottomonium:O(3S1)\[1S0(8)\]"|pvec name="Bottomonium:O(3S1)\[3P0(8)\]"' $P/OniaProcesses.xml | head -40
echo "########## Charmonium pvec line numbers ##########"
grep -n 'pvec name="Charmonium:O(3S1)' $P/OniaProcesses.xml
echo "########## all fvec names charmonium 3S1 ##########"
grep -n 'fvec name="Charmonium:' $P/OniaProcesses.xml | head -20
echo "########## all fvec names bottomonium 3S1 ##########"
grep -n 'fvec name="Bottomonium:' $P/OniaProcesses.xml | head -25
