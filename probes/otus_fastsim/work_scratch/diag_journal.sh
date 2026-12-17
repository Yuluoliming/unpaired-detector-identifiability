echo "=== boots ==="; journalctl --list-boots 2>/dev/null | tail -5
echo "=== oomd/kill entries ==="; journalctl --since "2026-11-07 03:50:00" --until "2026-11-07 11:00:00" 2>/dev/null | grep -iE "oom|kill|terminat" | head -40
echo "=== journal files ==="; ls -la /var/log/journal 2>/dev/null | head -5
echo "=== systemd-oomd ==="; systemctl is-active systemd-oomd 2>/dev/null; systemctl status systemd-oomd --no-pager 2>/dev/null | head -10