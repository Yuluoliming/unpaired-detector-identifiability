#!/bin/bash
set -u
echo "=== nproc ==="; nproc
echo "=== g++ ==="; g++ --version | head -1
echo "=== hep dir ==="; ls ~/hep
echo "=== pythia version ==="; grep -m1 "PYTHIA_VERSION" ~/hep/pythia8/include/Pythia8/Pythia.h
echo "=== xmldoc count ==="; ls ~/hep/pythia8/share/Pythia8/xmldoc | wc -l
echo "=== xmldoc matches ==="; ls ~/hep/pythia8/share/Pythia8/xmldoc | grep -iE "phase|onia|charm|bottom|hadron|time|random|master"
echo "=== old work dirs ==="; ls ~/t4b_work 2>/dev/null; ls ~/t4_work 2>/dev/null | head
