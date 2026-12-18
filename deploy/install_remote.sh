#!/usr/bin/env bash
set -euo pipefail

mkdir -p /opt/guandan-ai/logs
tar -xzf /tmp/guandan-ai.tar.gz -C /opt/guandan-ai
rm -f /tmp/guandan-ai.tar.gz

cd /opt/guandan-ai
PY_BIN="$(command -v python3)"
echo "Using Python: $PY_BIN ($($PY_BIN --version))"
"$PY_BIN" -m unittest discover -s tests -v

sed "s|/usr/bin/python3|$PY_BIN|g" /opt/guandan-ai/deploy/guandan-a.service > /etc/systemd/system/guandan-a.service
sed "s|/usr/bin/python3|$PY_BIN|g" /opt/guandan-ai/deploy/guandan-b.service > /etc/systemd/system/guandan-b.service

systemctl daemon-reload
systemctl enable guandan-a guandan-b
systemctl restart guandan-a guandan-b

sleep 1
systemctl --no-pager --full status guandan-a guandan-b
ss -tlnp | grep -E '8000|8001'
