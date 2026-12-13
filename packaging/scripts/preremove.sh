#!/bin/sh
set -eu

# Stop only on real removal (deb "remove", rpm "$1 = 0"). On upgrade (deb
# "upgrade", rpm "$1 >= 1") the service keeps running and postinstall
# try-restarts it onto the new binary.
if [ "${1:-}" = "remove" ] || [ "${1:-}" = "0" ]; then
  if command -v deb-systemd-invoke >/dev/null 2>&1; then
    deb-systemd-invoke stop vllm-manager.service >/dev/null 2>&1 || true
  elif command -v systemctl >/dev/null 2>&1; then
    systemctl stop vllm-manager.service >/dev/null 2>&1 || true
  fi
  if command -v deb-systemd-helper >/dev/null 2>&1; then
    deb-systemd-helper disable vllm-manager.service >/dev/null 2>&1 || true
  elif command -v systemctl >/dev/null 2>&1; then
    systemctl disable vllm-manager.service >/dev/null 2>&1 || true
  fi
fi
