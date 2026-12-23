---
title: REST API Reference
sidebar_label: REST API
sidebar_position: 2
---

# REST API Reference

The vLLM GPU Manager web console communicates with the backend via JSON REST APIs under `/api`. Request bodies are limited to 1 MiB unless an endpoint states a lower limit.

---

## Authentication Endpoints

### `GET /api/auth/status`
Check whether dashboard authentication is required and whether the current session is valid.

**Response**:
```json
{
  "required": true,
  "authenticated": true
}
```

### `POST /api/auth/login`
Create an authenticated browser session cookie.

**Request Body**:
```json
{
  "password": "your-dashboard-password"
}
```

### `POST /api/auth/logout`
Delete the server-side session and clear the session cookie.

---

## Hardware & Settings Endpoints

### `GET /api/gpus`
Return real-time telemetry from `nvidia-smi`.

**Response**:
```json
[
  {
    "id": 0,
    "uuid": "GPU-12345678-...",
    "name": "NVIDIA A100-SXM4-80GB",
    "memory_total": 87241523200,
    "memory_used": 1288490188,
    "memory_free": 85953033012,
    "memory_percent": 1.48,
    "gpu_utilization": 0,
    "compute_capability": "8.0",
    "processes": []
  }
]
```

### `GET /api/settings`
Read Hugging Face cache configuration, secret statuses, disk usage, and host RAM.

### `POST /api/settings`
Update Hugging Face cache path or token secrets.

---

## Model Lifecycle Endpoints

### `GET /api/models/active`
List managed vLLM serving containers and their health status.

### `GET /api/models/downloaded`
List cached models and their on-disk sizes.

### `POST /api/models/best-fit`
Calculate a read-only deployment proposal for one downloaded model. Uses the same dashboard authentication and origin checks as other APIs. The body is limited to 16 KiB; unknown fields and trailing JSON are rejected.

```json
{
  "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "purpose": "coding",
  "target_context": 0,
  "gpu_mode": "automatic",
  "gpu_ids": [],
  "concurrent_requests": 1,
  "typical_tokens": 0,
  "constraints": {
    "dtype": "auto",
    "kv_cache_dtype": "auto",
    "parallelism_mode": "tensor",
    "cpu_offload_gb": "0",
    "max_num_seqs": 256,
    "has_extra_args": false,
    "speculative": false,
    "expert_parallel": false,
    "language_model_only": false
  }
}
```

Purposes: `conversation`, `coding`, `documents`, `custom`. Custom requires an exact `target_context` from 1 to 16,777,216; other purposes use `0` and their backend policy ceiling. `gpu_mode: "selected"` requires 1–64 distinct GPU IDs; automatic requires an empty list. Concurrency is 1–256; more than one request requires positive `typical_tokens` including generated output.

A successful HTTP response contains:

- `status`: `recommended`, `limited_context`, `requested_target_not_met`, `cannot_fit`, or `cannot_estimate`.
- `proposal`: an allowlisted patch (`gpus`, `gpu_ids` array, `parallelism_mode`, `mem_util` string, `max_len` integer), or `null` when no safe proposal exists. The start API continues to use its existing string fields; this is not a start request.
- `targets`: preferred/proposed/model context limits and separate context/workload outcomes.
- `assumptions`: policy version, expected concurrency, typical tokens, evaluated live tokens, and interpretation.
- `resources`: per-GPU budget, weights, KV pool, runtime reserve, spare budget, and outside-vLLM host reserve in bytes.
- `reasons`, `warnings`, `confidence`, `calculated_at`, and `input_fingerprint`.

No-fit and unsupported metadata are ordinary structured results, not server errors. Bad inputs return 400; failed GPU/Docker snapshots return operational errors. The fingerprint is not a reservation or authorization token. This endpoint never starts/stops containers or downloads models. Deployment always revalidates resources.

### `GET /api/config`
Returns launch defaults and the `best_fit_profiles` policy list (`purpose`, `label`, `preferred_context`) consumed by the deployment dialog. Purpose ceilings are not model requirements.

### `POST /api/models/start`
Start a new serving container with VRAM preflight checks.

**Request Body**:
```json
{
  "model": "meta-llama/Llama-3.3-70B-Instruct",
  "port": 8080,
  "gpus": 4,
  "gpu_ids": "0,1,2,3",
  "mem_util": "0.90",
  "max_len": "32768",
  "kv_cache_dtype": "fp8",
  "dtype": "bfloat16",
  "parallelism_mode": "tensor"
}
```

To update a stopped server, also send its container ID as `replace_container_id`. The old container is removed only after the new one has started; if the start fails, the old one is kept.

If the vLLM image is not on the host yet, it is pulled first and the request stays open until the pull ends (up to 1 hour).

### `POST /api/models/stop`
Stop a serving container by port (`{"port": 8080}`). Its route moves to another running copy of the same model, if there is one. A per-server API key is kept until the container is removed.

### `POST /api/models/restart`
Restart an existing container by container ID (`{"container_id": "..."}`).

### `POST /api/models/remove`
Remove a stopped container by container ID (`{"container_id": "..."}`).

### `POST /api/models/download`
Start a background model download (`{"model": "Qwen/Qwen2.5-Coder-7B-Instruct"}`).

### `GET /api/models/download/progress?model=<id>`
Report a download: `{"state": "running|succeeded|failed|stopped", "downloaded_bytes": N, "exit_code": N, "error": "..."}`. `failed` includes the exit code and the end of the container log; the finished download container is removed once its state has been reported.

### `POST /api/models/downloaded/delete`
Purge a cached model directory (`{"model": "..."}`).

### `GET /api/models/logs/stream?container_id=<id>`
Stream container stdout and stderr logs via Server-Sent Events (SSE). For a stopped container, the last 2,000 lines are returned. A container the manager did not create returns an error.

---

## OpenAI Reverse Proxy Endpoints

### `GET /v1/models`
List routed models available for inference.

### `POST /v1/chat/completions`
Send standard OpenAI chat completion requests (supports streaming).

### `POST /v1/completions`
Send raw text completion requests.
