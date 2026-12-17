#!/usr/bin/env bash
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
echo "=== Source/make_opts FFLAGS lines ==="
grep -nE 'FFLAGS|F90FLAGS|F77' "$MG/Source/make_opts" | head -10
echo
echo "=== the '$' descriptor sites in MG5's symmetry template ==="
grep -rn 'I1\$' "$MG/Template/LO/Source/" "$MG/Template/" 2>/dev/null | head -5
grep -rn '\$)' "$MG/Template/LO/SubProcesses/symmetry.f" 2>/dev/null | head -5
echo
echo "=== does symmetry.f exist in the run and where is it from? ==="
ls -l "$HOME/hep/mg5_runs/z_smoke/SubProcesses/P1_qq_ll/symmetry.f" 2>/dev/null
echo "=== offending lines ==="
grep -n 'I1\$' "$HOME/hep/mg5_runs/z_smoke/SubProcesses/P1_qq_ll/"*.f 2>/dev/null | head
echo DONE
