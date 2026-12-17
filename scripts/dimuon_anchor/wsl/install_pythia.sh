#!/usr/bin/env bash
# Build Pythia8 from source. Purpose: a truth-level physics prior (and QED final
# state radiation) for the dimuon resonances, NOT a detector response.
# The detector response must keep being anchored on the real data, otherwise the
# project degenerates into "needs MC pairs", i.e. into OTUS.
set -o pipefail
PREFIX="$HOME/hep"
mkdir -p "$PREFIX" && cd "$PREFIX" || exit 1

if [ -f "$PREFIX/pythia8/lib/libpythia8.so" ] || [ -d "$PREFIX/pythia8312" ]; then
  echo "pythia appears already present; skipping fetch"
else
  ok=""
  for v in 8318 8317 8316 8312; do
    url="https://pythia.org/releases/pythia83/pythia${v}.tgz"
    echo "trying $url"
    if wget -q --timeout=60 "$url"; then
      tar xzf "pythia${v}.tgz" && ok="$v" && break
    fi
  done
  if [ -z "$ok" ]; then echo "FETCH FAILED"; exit 2; fi
  echo "fetched pythia$ok"
fi

cd "$PREFIX"/pythia83*/ || exit 1
echo "configuring..."
./configure --prefix="$PREFIX/pythia8" >/tmp/pythia_conf.log 2>&1 || { tail -30 /tmp/pythia_conf.log; exit 3; }
echo "building (this takes a few minutes)..."
make -j"$(nproc)" >/tmp/pythia_make.log 2>&1 || { tail -40 /tmp/pythia_make.log; exit 4; }
make install >/tmp/pythia_install.log 2>&1 || { tail -30 /tmp/pythia_install.log; exit 5; }
echo "--- verify ---"
ls -la "$PREFIX/pythia8/lib/libpythia8.so" 2>/dev/null || echo "lib missing"
ls "$PREFIX"/pythia8/include/Pythia8/Pythia.h 2>/dev/null || echo "header missing"
echo "PYTHIA8_DIR=$PREFIX/pythia8"
echo "DONE"
