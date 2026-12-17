#!/bin/bash
P=~/hep/pythia8/share/Pythia8/xmldoc
echo "########## Bottomonium 410-450 ##########"
sed -n '410,450p' $P/OniaProcesses.xml
echo "########## Bottomonium states(3DJ) ##########"
sed -n '596,650p' $P/OniaProcesses.xml
