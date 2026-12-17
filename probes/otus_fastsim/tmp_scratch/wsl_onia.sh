#!/bin/bash
P=/home/ahrixmarin/hep/pythia8318
echo "=== version ==="
grep -n "PYTHIA_VERSION\|VERSION_NUMBER" $P/include/Pythia8/Pythia.h | head -5
ls $P/lib | head
echo "=== Onia settings in Settings.xml ==="
grep -n "Onia:" $P/share/Pythia8/xmldoc/Settings.xml | head -40
echo "=== QEDshower defaults ==="
grep -n -A3 "name=\"TimeShower:QEDshowerByL\"" $P/share/Pythia8/xmldoc/Settings.xml
grep -n -A3 "name=\"TimeShower:QEDshowerByQ\"" $P/share/Pythia8/xmldoc/Settings.xml
grep -n -A3 "name=\"SpaceShower:QEDshowerByL\"" $P/share/Pythia8/xmldoc/Settings.xml
echo "=== Random:seed default ==="
grep -n -A6 "name=\"Random:seed\"" $P/share/Pythia8/xmldoc/Settings.xml
echo "=== Charmonium/Bottomonium prefixes in Settings ==="
grep -n "Charmonium:\|Bottomonium:" $P/share/Pythia8/xmldoc/Settings.xml | head -20
echo "=== nproc ==="
nproc
