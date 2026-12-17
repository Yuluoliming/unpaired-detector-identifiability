#!/bin/bash
set -u
echo "--- is the private key passphrase-protected? ---"
if ssh-keygen -y -f "$HOME/.ssh/uci_hpc3" </dev/null >/dev/null 2>/tmp/keyerr; then
  echo "UNENCRYPTED (no passphrase) -> the key itself is simply not accepted by the server"
else
  echo "ENCRYPTED or unreadable:"
  sed -n '1,3p' /tmp/keyerr
fi
echo "--- ssh-agent ---"
ssh-add -l 2>&1 || true
echo "--- public key (safe to share; add it to the server if needed) ---"
cat "$HOME/.ssh/uci_hpc3.pub"
echo "--- default identities in ~/.ssh ---"
ls -1 "$HOME/.ssh" | grep -v known_hosts
