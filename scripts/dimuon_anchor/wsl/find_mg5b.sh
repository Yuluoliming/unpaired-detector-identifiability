#!/usr/bin/env bash
# Locate a working MG5_aMC@NLO download. Several URL shapes are tried because
# the launchpad layout has changed and cern.ch/... /latest now 404s.
set -o pipefail
echo "=== series page 3.5 ==="
curl -sL --max-time 30 "https://launchpad.net/mg5amcnlo/3.5" \
  | grep -oE 'href="[^"]*(download|tar\.gz)[^"]*"' | head -20

echo
echo "=== direct launchpad +download page ==="
curl -sL --max-time 30 "https://launchpad.net/mg5amcnlo/3.5/+download" \
  | grep -oE 'https?://[^"]*\.tar\.gz' | sort -u | head -10

echo
echo "=== pypi ==="
curl -sL --max-time 30 "https://pypi.org/pypi/mg5amcnlo/json" \
  | head -c 400
echo

echo "=== github release tarball (HEAD) ==="
for u in "https://github.com/mg5amcnlo/mg5amcnlo/archive/refs/tags/v3.5.8.tar.gz" \
         "https://github.com/mg5amcnlo/mg5amcnlo/archive/refs/heads/master.tar.gz"; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 25 -L -r 0-1023 "$u" 2>/dev/null)
  echo "  HTTP $code  $u"
done
echo DONE
