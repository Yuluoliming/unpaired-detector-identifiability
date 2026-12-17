#!/usr/bin/env bash
# Smoke test: does MG5 3.5.8 generate a Z -> mu+ mu- process here?
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
cd "$MG" || exit 2
echo "=== version ==="
cat VERSION
python3 --version
python3 -c "import numpy;print('numpy', numpy.__version__)"

echo "=== generate only (no launch) ==="
cat > /tmp/mg5_smoke.txt <<'EOF'
set automatic_html_opening False
set notification_center False
import model sm
generate p p > z > mu+ mu-
output /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
timeout 900 ./bin/mg5_aMC /tmp/mg5_smoke.txt 2>&1 | tail -25

echo "=== produced? ==="
ls -d "$HOME/hep/mg5_runs/z_smoke" 2>/dev/null && ls "$HOME/hep/mg5_runs/z_smoke" | head
echo DONE
