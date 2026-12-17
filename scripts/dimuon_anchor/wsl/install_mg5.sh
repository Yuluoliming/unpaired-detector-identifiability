#!/usr/bin/env bash
# Install Madgraph5_aMC@NLO 3.5.8 into ~/hep/mg5amcnlo and its Python deps.
# Source: the official GitHub mirror (launchpad paths 404 as of this run).
set -o pipefail
DEST="$HOME/hep"
mkdir -p "$DEST"
cd "$DEST" || exit 2

echo "=== 1. Python dependencies ==="
if ! python3 -c "import numpy, six, sympy" 2>/dev/null; then
  echo "  trying apt (no sudo password expected in this environment)"
  (sudo -n apt-get install -y -q python3-numpy python3-six python3-sympy python3-cython 2>&1 | tail -5) \
    || echo "  apt path unavailable or declined"
fi
if ! python3 -c "import numpy, six, sympy" 2>/dev/null; then
  echo "  falling back to pip --user"
  python3 -m pip install --user --break-system-packages -q \
      "numpy<2.3" six sympy cython 2>&1 | tail -5
fi
echo -n "  numpy:   "; python3 -c "import numpy;print(numpy.__version__)" 2>&1 | head -1
echo -n "  sympy:   "; python3 -c "import sympy;print(sympy.__version__)" 2>&1 | head -1
echo -n "  six:     "; python3 -c "import six;print(six.__version__)" 2>&1 | head -1

echo "=== 2. download MG5 3.5.8 ==="
TARB=MG5_aMC_v3.5.8.tar.gz
if [ ! -s "$TARB" ]; then
  wget -q --show-progress --timeout=60 -O "$TARB" \
    "https://github.com/mg5amcnlo/mg5amcnlo/archive/refs/tags/v3.5.8.tar.gz" \
    || { echo "DOWNLOAD FAILED"; exit 3; }
fi
ls -lh "$TARB"

echo "=== 3. unpack ==="
rm -rf mg5amcnlo mg5amcnlo-3.5.8
tar xzf "$TARB" || { echo "UNTAR FAILED"; exit 4; }
[ -d mg5amcnlo-3.5.8 ] && mv mg5amcnlo-3.5.8 mg5amcnlo
ls "$DEST/mg5amcnlo" | head

echo "=== 4. version check ==="
cd "$DEST/mg5amcnlo" || exit 5
./bin/mg5_aMC --version 2>&1 | tail -5
echo DONE
