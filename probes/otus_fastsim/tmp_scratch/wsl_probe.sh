#!/bin/bash
echo "=== HOME ==="
echo $HOME
echo "=== /mnt/c exists ==="
ls -d /mnt/c 2>/dev/null
echo "=== hep tree (2 levels) ==="
find /home/ahrixmarin/hep -maxdepth 2 -type d | head -60
echo "=== pythia8 dir ==="
ls -la /home/ahrixmarin/hep/pythia8
echo "=== pythia8318 dir ==="
ls -la /home/ahrixmarin/hep/pythia8318
echo "=== grep zwriter across home ==="
grep -rIl --exclude-dir=.cache --exclude-dir=.local --exclude-dir=micromamba "zwriter" /home/ahrixmarin 2>/dev/null | head -20
echo "=== grep Onia across home (files) ==="
grep -rIl "Onia:all" /home/ahrixmarin 2>/dev/null | head -30
echo "=== cmnd files ==="
find /home/ahrixmarin -name "*.cmnd" 2>/dev/null | head -30
