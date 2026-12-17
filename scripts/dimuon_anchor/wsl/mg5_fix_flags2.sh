#!/usr/bin/env bash
# MG5 copies Template/LO/Source/make_opts into the process dir at `output` time,
# so patching the template afterwards does nothing for an existing process.
# Patch the process's own make_opts and rebuild.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
export PYTHIA8DATA="$PY8/share/Pythia8/xmldoc"
export PYTHIA8="$PY8"

echo "=== existing flag files in the process dir ==="
ls -l "$RUN/Source/make_opts" "$RUN/SubProcesses/P1_qq_ll/makefile" 2>/dev/null | head

for MO in "$RUN/Source/make_opts" "$RUN/SubProcesses/P1_qq_ll/make_opts"; do
  [ -f "$MO" ] || continue
  echo "--- patching $MO"
  grep -nE '^ *FFLAGS' "$MO" | head -3
  if ! grep -q 'fdec' "$MO"; then
    sed -i -E 's|^(FFLAGS[ \t]*=[ \t]*)|\1-std=legacy -fdec |' "$MO"
    sed -i -E 's|^(FFLAGS[ \t]*\+=?[ \t]*)|\1-std=legacy -fdec |' "$MO"
    # collapse any duplicated insertions
    sed -i -E 's|(-std=legacy -fdec )+|-std=legacy -fdec |g' "$MO"
  fi
  grep -nE '^ *FFLAGS' "$MO" | head -3
done

echo "=== also export the flag so the subprocess make inherits it ==="
export FFLAGS="-std=legacy -fdec -w -fPIC"
export FCFLAGS="$FFLAGS"

echo "=== rebuild + relaunch ==="
rm -rf "$RUN/SubProcesses/P1_qq_ll"/{gensym,*.o} "$RUN/run_01" 2>/dev/null
cat > /tmp/mg5_launch_z5.txt <<'EOF'
set automatic_html_opening False
set notification_center False
launch /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
cd "$MG" || exit 4
timeout 4000 ./bin/mg5_aMC /tmp/mg5_launch_z5.txt 2>&1 | tail -18
echo "=== products ==="
ls -lh "$RUN/Events/" 2>/dev/null | head
echo DONE
