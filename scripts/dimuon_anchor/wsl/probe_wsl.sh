#!/usr/bin/env bash
# Probe the WSL environment for a Madgraph5 + Pythia toolchain.
echo "--- kernel ---"
uname -srm
echo "--- tools ---"
for c in mg5_aMC pythia8-config python3 gfortran g++ make cmake tar wget curl; do
  printf "%-16s" "$c"
  command -v "$c" || echo MISSING
done
echo "--- candidate install dirs ---"
ls -d "$HOME"/MG5_aMC* "$HOME"/mg5amcnlo* /opt/MG5* "$HOME"/pythia* /opt/pythia* 2>/dev/null || echo "none found"
echo "--- apt packages of interest ---"
(dpkg -l 2>/dev/null | grep -iE 'pythia|hepmc|fastjet|root-system' | head -20) || true
echo "--- python ---"
python3 -c 'import sys; print(sys.version)' 2>&1 | head -2
python3 -c 'import numpy; print("numpy", numpy.__version__)' 2>&1 | head -2
echo "--- disk / memory ---"
df -h "$HOME" 2>/dev/null | tail -1
free -g 2>/dev/null | head -2
echo "--- network ---"
(getent hosts pypi.org >/dev/null 2>&1 && echo "dns ok") || echo "dns FAIL"
