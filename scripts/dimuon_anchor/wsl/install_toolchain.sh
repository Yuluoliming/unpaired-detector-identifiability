#!/usr/bin/env bash
# Install the compiler toolchain needed to build Madgraph5_aMC@NLO + Pythia8.
# Authorised by the user ("物理的先验可以使用 Madgraph5+Pythia，使用 wsl").
set -o pipefail
export DEBIAN_FRONTEND=noninteractive
echo "[1/2] apt-get update"
apt-get update -y
echo "[2/2] install toolchain"
apt-get install -y --no-install-recommends \
    build-essential gfortran python3-pip python3-dev \
    libboost-all-dev zlib1g-dev libssl-dev libgsl-dev \
    git cmake rsync
rc=$?
echo "apt rc=$rc"
echo "--- verify ---"
for c in gcc g++ gfortran make cmake python3 pip3; do
  printf "%-10s" "$c"
  command -v "$c" || echo MISSING
done
gfortran --version 2>/dev/null | head -1
python3 -m pip --version 2>&1 | head -1
echo "DONE rc=$rc"
