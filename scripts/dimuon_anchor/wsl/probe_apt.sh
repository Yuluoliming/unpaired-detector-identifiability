#!/usr/bin/env bash
# Can we install the Madgraph5 + Pythia toolchain? Check identity and apt.
echo "uid=$(id -u) user=$(id -un)"
if command -v apt-get >/dev/null; then
  echo "apt-get: $(apt-get --version | head -1)"
  echo "--- simulated install (no changes) ---"
  apt-get -s install -y build-essential gfortran libboost-all-dev >/tmp/aptsim.log 2>&1
  rc=$?
  echo "simulate rc=$rc"
  grep -cE '^Inst ' /tmp/aptsim.log 2>/dev/null | sed 's/^/packages to install: /'
  tail -3 /tmp/aptsim.log
else
  echo "apt-get MISSING"
fi
echo "--- pip ---"
python3 -m pip --version 2>&1 | head -2
