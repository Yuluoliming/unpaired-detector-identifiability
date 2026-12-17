#!/usr/bin/env bash
# Can we install Madgraph5_aMC@NLO in this WSL? Check network + prerequisites.
echo "=== network to the MG5 host ==="
for u in https://cern.ch/madgraph5_aMCatNLO/latest https://launchpad.net/mg5amcnlo; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -L "$u" 2>/dev/null)
  echo "  $u -> HTTP $code"
done
echo "=== prerequisites ==="
for c in python3 gfortran make g++ wget curl tar; do
  printf '  %-10s ' "$c"
  command -v "$c" >/dev/null 2>&1 && command -v "$c" || echo MISSING
done
echo "  python3 version: $(python3 --version 2>&1)"
echo "=== python packages MG5 needs ==="
python3 - <<'PY'
for m in ("numpy", "six", "sympy", "cython"):
    try:
        __import__(m); print("  ", m, "OK")
    except Exception:
        print("  ", m, "MISSING")
PY
echo "=== disk space in \$HOME ==="
df -h "$HOME" | tail -1
echo DONE
