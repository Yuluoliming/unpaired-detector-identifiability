#!/usr/bin/env bash
set -o pipefail
RUN="$HOME/hep/mg5_runs/z_smoke"
SUB="$RUN/SubProcesses/P1_qq_ll"
echo "=== subprocess dir ==="
ls "$SUB" 2>/dev/null | head -20
echo
echo "=== results.dat (what get_helicity parses) ==="
if [ -f "$SUB/results.dat" ]; then
  tail -8 "$SUB/results.dat"
else
  echo "  no results.dat"
fi
echo
echo "=== does the compiled executable run? ==="
EXE="$SUB/check"
[ -x "$EXE" ] || EXE="$SUB/survey"
[ -x "$EXE" ] && echo "  found $EXE" || echo "  no check/survey binary"
echo
echo "=== try running the matrix element directly (first lines of output) ==="
if [ -x "$SUB/check" ]; then
  cd "$SUB" && echo "0" | head -1 > /dev/null
  timeout 60 ./check 2>&1 | head -12
fi
echo
echo "=== ldd on the binary: missing libs? ==="
[ -f "$SUB/check" ] && ldd "$SUB/check" 2>&1 | grep -i 'not found' || echo "  (none or no binary)"
echo DONE
