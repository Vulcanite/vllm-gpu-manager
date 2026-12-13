#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

grep -q '^Apache License$' LICENSE
# Build go-licenses with the local toolchain and use that toolchain's GOROOT:
# `go run` under a different toolchain cannot resolve standard-library packages.
tool_dir="$(mktemp -d)"
trap 'rm -rf "$tool_dir"' EXIT
GOBIN="$tool_dir" GOTOOLCHAIN=local go install github.com/google/go-licenses@v1.6.0
GOROOT="$(go env GOROOT)" "$tool_dir/go-licenses" check ./...
node <<'NODE'
const lock = require('./frontend/package-lock.json')
const denied = /^(AGPL|GPL)/i
for (const [name, pkg] of Object.entries(lock.packages || {})) {
  if (!name || pkg.dev === true) continue
  if (!pkg.license) throw new Error(`missing frontend production license: ${name}`)
  if (denied.test(pkg.license)) throw new Error(`unsupported frontend production license ${pkg.license}: ${name}`)
}
console.log('Frontend production dependency licenses: OK')
NODE

# THIRD_PARTY_NOTICES.md must match the current dependency set.
./scripts/gen-notices.sh --check
