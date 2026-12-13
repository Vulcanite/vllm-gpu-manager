---
title: Contributing
sidebar_position: 6
---

# Contributing

Thank you for your interest in contributing to **vLLM GPU Manager**!

---

## Development Workflow

### 1. Prerequisites
- **Go**: 1.23+
- **Node.js**: 20+
- **Docker**: Docker Engine with NVIDIA Container Toolkit

### 2. Fork and Clone
```bash
git clone https://github.com/Vulcanite/vllm-gpu-manager.git
cd vllm-gpu-manager
```

### 3. Frontend Development
Run the Vite development server with proxying to the backend:

```bash
cd frontend
npm install
npm run dev
```

The dev server (port 5173) proxies `/api` to the backend on `localhost:9090`, so the browser sees `/api` as same-origin and no CORS setup is needed. If you serve the UI from another origin that calls the backend directly, list that exact origin in `VLLM_MANAGER_ALLOWED_ORIGINS` (comma-separated, e.g. `VLLM_MANAGER_ALLOWED_ORIGINS=http://localhost:5173`); other localhost ports are not trusted.

### 4. Running Backend Tests
Execute unit tests with the Go race detector enabled:

```bash
go test -v -race ./...
```

### 5. Building Documentation
Typecheck and build the Docusaurus documentation site locally:

```bash
npm install
npm run typecheck
npm run docs:build
```

---

## Pull Request Guidelines

1. **Keep Pull Requests Focused**: Target a specific feature, bug fix, or documentation improvement.
2. **Add Tests**: Include unit tests in `api/` or root `*_test.go` files covering new logic or bug reproductions.
3. **Preserve Compatibility**: Ensure CLI flag syntax and REST API schemas remain backwards compatible.
4. **License Compliance**: Dependencies must be compatible with the **Apache-2.0** license. Run `./scripts/check-licenses.sh` to verify. After adding, removing or upgrading a Go module or frontend dependency, run `./scripts/gen-notices.sh` (after `npm --prefix frontend ci`) and commit the regenerated `THIRD_PARTY_NOTICES.md`; the license check fails when it is stale.
