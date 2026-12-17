#!/bin/bash
P=~/hep/pythia8
echo "=== top ==="; ls $P
echo "=== include ==="; ls $P/include/Pythia8 | head -20
echo "=== src? ==="; ls $P/src 2>/dev/null | head -5
echo "=== share examples count ==="; ls $P/share/Pythia8/examples 2>/dev/null | wc -l
echo "=== lib ==="; ls $P/lib
