#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/mfo/phase10a_5h
start=$(cat manifest/start_epoch)
while [[ ! -f manifest/matrix_done ]] && (( $(date +%s) < start + 17130 )); do sleep 12; done
/root/miniconda3/bin/python3 scripts/report.py .
sha256sum scripts/*.py scripts/*.sh >manifest/scripts_sha256.txt
date -Is >manifest/export_finished.txt
tar --exclude='*/kv' --exclude='*/__pycache__' -czf /tmp/doccache-phase10a-export.tar.gz -C .. phase10a_5h
sha256sum /tmp/doccache-phase10a-export.tar.gz >/tmp/doccache-phase10a-export.sha256
