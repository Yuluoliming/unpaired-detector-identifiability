#!/usr/bin/env bash
# Discover the newest MG5_aMC@NLO tarball URL.
set -o pipefail
echo "=== launchpad series listing ==="
curl -s --max-time 30 "https://launchpad.net/mg5amcnlo" \
  | grep -oE 'https?://launchpad.net/mg5amcnlo/[0-9.]+' | sort -u | tail -8
echo
echo "=== candidate tarball URLs (HEAD check) ==="
for v in 3.5.8 3.5.7 3.5.6 3.5.4 3.5.0; do
  for pat in "MG5_aMC_v${v}.tar.gz" "MG5_aMC_v${v//./_}.tar.gz"; do
    url="https://launchpad.net/mg5amcnlo/3.5/${v}/+download/${pat}"
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 -I -L "$url" 2>/dev/null)
    # launchpad may not answer HEAD; fall back to a ranged GET
    if [ "$code" != "200" ]; then
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -L -r 0-1023 "$url" 2>/dev/null)
    fi
    echo "  HTTP $code  $url"
  done
done
echo DONE
