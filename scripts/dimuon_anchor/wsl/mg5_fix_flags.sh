#!/usr/bin/env bash
# The real fix: MG5's generated symmetry.f uses the non-standard '$' edit
# descriptor, which gfortran 15 rejects. Enable the DEC extensions in MG5's own
# template build flags so every generated subprocess inherits them.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
MO="$MG/Template/LO/Source/make_opts"
export PYTHIA8DATA="$PY8/share/Pythia8/xmldoc"
export PYTHIA8="$PY8"

echo "=== before ==="
grep -nE '^ *FFLAGS' "$MO" | head -4

if ! grep -q 'fdec' "$MO"; then
  sed -i -E 's|^( *FFLAGS[ \t]*[:+]?=[ \t]*)(.*)$|\1-ststd=legacy -fdec \2|' "$MO"
  # the sed above is only a safety net; do it explicitly and idempotently:
  sed -i -E 's|-ststd=legacy -fdecc|-std=legacy -fdec|g' "$MO"
  sed -i -E 's|-std=legacy -fdec -std=legacy -fdec|-std=legacy -fdec|g' "$MO"
fi
sed -i -E 's|-ststd=legacy|-std=legacy|g' "$MO"
echo "=== after ==="
grep -nE '^ *FFLAGS' "$MO" | head -4

echo "=== verify: compile the generated symmetry.f with those flags ==="
cd "$RUN/SubProcesses/P1_qq_ll" || exit 3
FLAGS=$(grep -E '^ *FFLAGS' "$MO" | head -1 | sed -E 's/^ *FFLAGS[ \t]*[:+]?=[ \t]*//' | sed -E 's/#.*//')
echo "  flags: $FLAGS"
gfortran $FLAGS -c symmetry.f -o /tmp/sym_ok.o 2>&1 | head -8 && echo "  symmetry.f OK"

echo "=== clean the old build and relaunch ==="
rm -rf "$RUN/SubProcesses/P1_qq_ll"/{gensym,*.o,*.so} "$RUN/run_01" "$RUN/SubProcesses/P1_qq_ll/madevent_forhel" 2>/dev/null
cat > /tmp/mg5_launch_z4.txt <<'EOF'
set automatic_html_opening False
set notification_center False
launch /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
cd "$MG" || exit 4
timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_z4.txt 2>&1 | tail -22
echo "=== products ==="
ls -lh "$RUN/Events/" 2>/dev/null | head
echo DONE
