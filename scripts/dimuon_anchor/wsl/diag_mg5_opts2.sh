#!/usr/bin/env bash
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
echo "=== where do build flags live in 3.5.8? ==="
find "$MG" -name 'make_opts*' -o -name '*.mk' 2>/dev/null | head -10
echo
echo "=== symmetry.f sources ==="
find "$MG" -name 'symmetry.f' 2>/dev/null | head -5
echo
echo "=== the offending descriptor, with context ==="
SF=$(find "$MG" -name 'symmetry.f' 2>/dev/null | head -1)
echo "file: $SF"
[ -n "$SF" ] && grep -n 'I1\$' "$SF" | head -5
[ -n "$SF" ] && sed -n '230,240p' "$SF"
echo
echo "=== how do generated runs get their FFLAGS? ==="
grep -rn 'FFLAGS' "$MG/Template/LO/" 2>/dev/null | head -8
echo DONE
