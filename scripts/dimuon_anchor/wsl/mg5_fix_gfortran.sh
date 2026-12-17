#!/usr/bin/env bash
# Fix the real cause: gfortran 15 rejects the non-standard '$' edit descriptor
# used by MG5's generated symmetry.f. Allow the DEC extensions and relaunch.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
export PYTHIA8DATA="$PY8/share/Pythia8/xmldoc"
export PYTHIA8="$PY8"

echo "=== gfortran version ==="
gfortran --version | head -1

echo "=== Source/make_opts: current FFLAGS ==="
grep -nE '^(FFLAGS|F90FLAGS|F77FLAGS|F77)' "$MG/Source/make_opts" | head

echo "=== add -std=legacy -fdec (idempotent) ==="
if ! grep -q 'std=legacy' "$MG/Source/make_opts"; then
  sed -i -E 's/^(FFLAGS[ \t]*=[ \t]*)/\1-std=legacy -fdec /' "$MG/Source/make_opts"
fi
grep -nE '^(FFLAGS)' "$MG/Source/make_opts" | head -3

echo "=== verify the flag actually fixes symmetry.f ==="
cd "$RUN/SubProcesses/P1_qq_ll" || exit 3
gfortran -std=legacy -fdec -c symmetry.f -o /tmp/sym_test.o 2>&1 | head -5 \
  && echo "  symmetry.f compiles with -std=legacy -fdec"

echo "=== clean and relaunch ==="
rm -rf "$RUN/SubProcesses/P1_qq_ll/gensym" "$RUN/run_01" 2>/dev/null
cat > /tmp/mg5_launch_z3.txt <<'EOF'
set automatic_html_opening False
set notification_center False
launch /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
cd "$MG" || exit 4
timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_z3.txt 2>&1 | tail -25
echo "=== products ==="
ls -lh "$RUN/Events/" 2>/dev/null | head
echo DONE
