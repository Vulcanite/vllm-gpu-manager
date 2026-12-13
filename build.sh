#!/bin/bash
set -euo pipefail

# Build from the repository root wherever this script is called from.
cd "$(dirname "$0")"

echo "Building React Frontend..."
rm -rf frontend/dist
npm --prefix frontend ci
npm --prefix frontend run build

echo "Running Golang Tests..."
go test ./...

echo "Building Golang Backend Binary..."
CGO_ENABLED=0 go build -o vllm-manager .

echo ""
echo "✅ Build complete! You can now run the CLI:"
echo "   ./vllm-manager"
echo ""
echo "Or start the dashboard:"
echo "   ./vllm-manager --dashboard --port 9090"
echo "   (The dashboard will be available at http://localhost:9090; add --https to enable TLS)"
echo ""
echo "To run it in the background:"
echo "   ./manager.sh start 9090"
