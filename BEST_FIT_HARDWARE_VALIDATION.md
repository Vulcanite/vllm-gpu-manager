# Best fit: single-GPU validation

Date: 2026-12-08. Scope: PR #18, including the server/download classification correction discovered during this test.

## Environment

- WSL2, NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB VRAM; driver 617.14.
- Docker Engine 29.6.2; GPU access verified using the existing CUDA probe image.
- Local image: `vllm/vllm-openai:v0.23.0`.
- Image ID: `sha256:6d8429e38e3747723ca07ee1b17972e09bb9c51c4032b266f24fb1cc3b22ed8f`.
- Cached model: `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775` (988,097,824 loadable weight bytes).
- Isolated dashboard/state directory and loopback-only server ports. Offline Hub mode; no model/image downloads. Original settings and the existing stopped port-8000 container were not changed.

## Proposal and observed startup

Best fit proposed GPU 0, tensor parallelism 1, **32,768 context tokens**, and **0.38 memory utilization** for one full-length request. Launched those settings unchanged, with default 256 max sequences, BF16/auto KV, prefix caching, and normal compilation/CUDA graphs enabled.

| Quantity | Estimate or observation |
|---|---|
| Proposed GPU budget | 3,262,581,309 bytes (~3.04 GiB) |
| Estimated weights with margin | 1,067,145,650 bytes (~0.99 GiB) |
| Estimated minimum KV pool / runtime reserve | 1 GiB / 1 GiB |
| Outside-vLLM host reserve | 256 MiB |
| vLLM-reported model memory | 0.93 GiB |
| vLLM-reported available KV memory | 1.15 GiB |
| vLLM-reported KV capacity | **100,496 tokens** |
| vLLM-reported full-context concurrency | 3.07× at 32,768 tokens |
| Actual CUDA graph pool | 0.36 GiB |
| `nvidia-smi` after readiness | 3,329 MiB used; 4,628 MiB free |

The server reached `/v1/models` readiness and successfully answered a chat-completion request. The capacity above is vLLM's startup report, not a benchmark or a sustained three-request concurrency test. GPU utilization budgets are not exact upper bounds on driver-reported total process memory; runtime/driver allocations can differ from the modeled budget.

## Other checks

- Real Best fit API accepts whitespace-padded CPU offload values. Zero permits sizing; positive offload retains the documented manual-sizing result rather than a malformed-request error.
- A Custom 40,960-token request correctly falls back to the cached model's configured 32,768 limit.
- Before allocation, a typical 12-request workload received a 0.87 utilization proposal. After starting the 0.38 server, submitting that stale proposal was rejected: combined commitment would be 125%.
- Recalculating that workload with the running server returns `cannot_fit`, not an applicable proposal.
- This exposed and fixed a bug where a running server's model label was mistaken for an active download. The existing filtered download helper is now reused. Regression tests cover running/restarting servers and active, completed, and unrelated downloads.
- The test container was removed and the temporary dashboard stopped. Free memory returned to ~7,948 MiB. No existing container was removed or restarted.

## Limits and evidence

This validates one cached dense model on one GPU. Multi-GPU operation, larger model/VRAM boundaries, other architectures/precisions, sustained concurrency, and manual browser/screen-reader acceptance are **not** hardware-validated here. Existing synthetic tests cover additional placement/capacity boundaries. Reserve constants were not reduced or generalized from this single successful result.

Local detailed evidence: `/tmp/vllm-best-fit-validation-o9snhnnc/` contains `summary.json`, requests/results, vLLM startup logs, and the inference response. These temporary logs are not required at runtime and are not committed. Earlier failed test attempts also cleaned up their own containers.
