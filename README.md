# vLLM GPU Manager

A lightweight, single-binary CLI and web console for running [vLLM](https://github.com/vllm-project/vllm) OpenAI-compatible servers as Docker containers on NVIDIA GPU Linux hosts.

This project is intentionally small. It is not a cluster scheduler, model platform, or desktop AI studio. It is an internal operations tool for a GPU server where you want a clear UI over Docker, `nvidia-smi`, Hugging Face cache management, and vLLM launch parameters.

Full documentation, including CLI/web guides, architecture, and the security model, is available at [vulcanite.github.io/vllm-gpu-manager](https://vulcanite.github.io/vllm-gpu-manager/).

Read [the story behind this project](https://amishtp.tech/blog/vllm-gpu-manager).

## Features

- **NVIDIA GPU monitoring:** Reads GPU memory and utilization from `nvidia-smi`.
- **CLI operations:** Manage GPUs, models, cache, and settings directly over SSH without starting the dashboard.
- **vLLM container lifecycle:** Start, stop, and restart managed vLLM Docker containers.
- **GPU placement controls:** Select GPU count, pin exact GPU IDs, and tune `--gpu-memory-utilization`.
- **VRAM launch checks:** Blocks launches when model weights plus estimated KV cache will not fit inside the requested GPU memory utilization budget.
- **KV cache estimation:** Reads downloaded model config files to estimate KV cache bytes per token and required KV memory for `--max-model-len`.
- **Hugging Face cache management:** Configure the host Hugging Face home directory, list cached models, download models, and delete cached model directories.
- **Download progress:** Starts model downloads in background Docker containers, tracks bytes on disk against the files being downloaded, and reports failures with the container's exit code and log tail.
- **Best fit autofill:** Proposes context, GPU placement, and memory utilization for a selected downloaded model using local metadata and currently available GPUs; no model catalog is required.
- **HF token handling:** Stores an optional Hugging Face token in `settings.json` with file mode `0600`.
- **vLLM API key handling:** Stores one optional global vLLM API key, optional per-server keys outside proxy mode, and proxy user API keys for `/v1/` clients.
- **Optional dashboard authentication:** Protect the web UI and JSON APIs with a simple password-backed session cookie.
- **Single binary deployment:** The React frontend is embedded into the Go binary using `go:embed`.

## Scope

The manager currently targets:

- Linux GPU hosts
- NVIDIA GPUs
- Docker
- NVIDIA Container Toolkit
- Configurable vLLM Docker image (defaults to `vllm/vllm-openai:v0.23.0`)
- Hugging Face Hub model cache layout
- internal/private network usage

It does not provide multi-user dashboard authorization, Kubernetes orchestration, or cluster scheduling. It **does** provide optional local HTTPS termination (via self-signed certificates) and a dynamic OpenAI proxy gateway that routes `/v1/` requests to active model containers.

## How It Works

The binary runs as either a local CLI or an optional Go `net/http` dashboard server. CLI commands call the same local Docker/GPU/cache code directly, so the dashboard does not need to be running for command-line use.

When dashboard mode is enabled, the backend serves the embedded React app and exposes internal JSON APIs under `/api`.

Runtime operations are performed through host integrations:

- `nvidia-smi` for GPU status
- Docker Engine API for container listing, inspection, creation, start, stop, restart, removal, image inspection, and image pulls
- Detached Docker Engine API containers using the configured vLLM Docker image and entrypoint `hf` for model downloads
- A short-lived Docker Engine API `alpine` container mounted at `<hf-home>/hub:/target` for cached model deletion

Managed Docker containers are labelled so the app can distinguish serving containers from download containers:

- `vllm-manager.managed=true`
- `vllm-manager.kind=server|download`
- `vllm-manager.model=<huggingface-model-id>`

## Requirements

Runtime host:

- Linux
- NVIDIA GPU drivers
- `nvidia-smi` available in `PATH`
- Docker installed and running
- NVIDIA Container Toolkit configured so Docker can satisfy NVIDIA GPU device requests
- Configured vLLM Docker image (defaults to `vllm/vllm-openai:v0.23.0`) available locally or pullable by Docker
- Read/write access to the configured Hugging Face cache directory

Build machine:

- Go version compatible with `go.mod`
- Node.js and npm

## Build

```bash
cd frontend
npm ci
cd ..

./build.sh
```

The build script runs the frontend build and compiles a standalone backend binary named `vllm-manager`.

To build directly from source without the helper:

```bash
cd frontend
npm ci
npm run build
cd ..
go test ./...
CGO_ENABLED=0 go build -trimpath -o vllm-manager .
```

The optional Alpine helper image (`alpine:3.22`, pinned by digest) is not a prerequisite. The manager pulls it automatically when a GPU runtime probe or cache deletion first needs it.

## Installation

GitHub Releases provide portable Linux binaries plus Debian and RPM packages for AMD64 and ARM64. A package install places the binary and runtime files at:

```text
/usr/bin/vllm-manager
/usr/lib/systemd/system/vllm-manager.service
/etc/vllm-manager/service.env
/var/lib/vllm-manager/settings.json
/var/lib/vllm-manager/audit.log
/var/lib/vllm-manager/certs/
/var/lib/vllm-manager/monitoring/
```

Install a downloaded package with:

```bash
sudo apt install ./vllm-manager_<version>_<arch>.deb
sudo vllm-manager service configure
sudo systemctl enable --now vllm-manager
```

Installation does not enable or start the service automatically. Packaged operational CLI commands normally need `sudo` because settings and secrets are owned by the dedicated `vllm-manager` service account.

Fresh installs initialize the Hugging Face home at `/var/lib/vllm-manager/.cache/huggingface`. Change it from Settings after the first start if models live on another filesystem.

For a source installation into `/usr/local/bin`:

```bash
./scripts/install.sh
```

The source installer builds and tests the project, installs the systemd unit, creates the `vllm-manager` user, and leaves the service disabled. Remove a source install with `./scripts/uninstall.sh`, or a packaged install with `sudo /usr/share/vllm-manager/scripts/uninstall.sh`. The helper asks before removing each managed model container and cached model, then separately confirms manager state and monitoring-volume deletion. Docker images are always preserved. Enter or `N` preserves the item. For noninteractive cleanup, pair `--yes` with the explicit `--remove-model-containers`, `--remove-model-cache`, `--purge`, and/or `--remove-monitoring-data` flags; `--yes` alone does not delete retained data.

## Release

Pushing a version tag that starts with `v` creates a GitHub Release and uploads portable Linux AMD64/ARM64 binaries, AMD64/ARM64 Debian and RPM packages, license files, and `SHA256SUMS`.

```bash
git tag v0.1.0
git push origin v0.1.0
```

The release workflow builds the React frontend first, embeds it into the Go binary, runs linting, backend tests, dependency-license checks, nFPM packaging, and Lintian validation, then publishes artifacts such as:

```text
vllm-manager-<tag>-linux-amd64
vllm-manager-<tag>-linux-arm64
vllm-manager_<version>_amd64.deb
vllm-manager_<version>_arm64.deb
vllm-manager-<version>-1.amd64.rpm
vllm-manager-<version>-1.arm64.rpm
SHA256SUMS
```

## CLI

```bash
./vllm-manager
```

Running with no arguments prints CLI help. Add `--json` to commands for machine-readable output.

Examples:

```bash
./vllm-manager gpu list
./vllm-manager model active
./vllm-manager model cached
./vllm-manager model download Qwen/Qwen2.5-Coder-7B-Instruct
./vllm-manager model progress Qwen/Qwen2.5-Coder-7B-Instruct
./vllm-manager model start Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 --gpus 1 --gpu-ids 0 --mem-util 0.85 --kv-cache-dtype auto
./vllm-manager model stop --port 8000
./vllm-manager cache delete Qwen/Qwen2.5-Coder-7B-Instruct --yes
./vllm-manager settings get --json
```

Destructive CLI commands prompt by default. Use `--yes` for non-interactive automation.

## Dashboard

```bash
./vllm-manager --dashboard --port 9090
```

By default, the dashboard binds to `127.0.0.1`. Bind the dashboard to a specific interface with `--host`. A non-loopback host needs `VLLM_MANAGER_PASSWORD`; the dashboard refuses to start without one, because anyone who reaches it controls Docker on the host:

```bash
VLLM_MANAGER_PASSWORD='change-me' ./vllm-manager --dashboard --host 0.0.0.0 --port 9090
```

To run on a trusted network without a password anyway, pass `--insecure-no-auth` (or set `VLLM_MANAGER_INSECURE_NO_AUTH=true`; `service configure --insecure-no-auth` for the systemd service).

Without a password, the dashboard API only answers requests addressed to `localhost` or an IP address. This blocks DNS rebinding, where a web page you visit points its own hostname at `127.0.0.1`. To reach a password-less dashboard by hostname, list it in `VLLM_MANAGER_ALLOWED_HOSTS` (comma-separated).

Browser API calls are accepted only from the dashboard's own origin. To let a UI served from another origin call the API, list that exact origin in `VLLM_MANAGER_ALLOWED_ORIGINS` (comma-separated, e.g. `http://localhost:5173`).

Dashboard HTTP is the default. Add `--https` to serve the dashboard with generated self-signed TLS files (`certs/server.crt` and `certs/server.key` for portable runs):

```bash
./vllm-manager --dashboard --port 9090 --https
```

Set `VLLM_MANAGER_PASSWORD` to require browser login before the dashboard can call `/api` endpoints:

```bash
VLLM_MANAGER_PASSWORD='change-me' ./vllm-manager --dashboard --port 9090
```

Dashboard mode enables the built-in `/v1/` OpenAI-compatible proxy gateway by default. Use `--no-proxy` only when you want to run the dashboard without the `/v1/` gateway:

```bash
./vllm-manager --dashboard --port 9090 --no-proxy
```

Run host checks before setup or after driver/Docker changes:

```bash
./vllm-manager doctor
./vllm-manager doctor --json
```

`doctor` checks Linux, `nvidia-smi`, visible NVIDIA GPUs, driver-supported CUDA, Docker access, NVIDIA container runtime signals, Hugging Face cache access, and dashboard TLS files. The host CUDA toolkit (`nvcc`) is reported when present but remains optional for Docker-based serving.

Dashboard startup runs strict prerequisite checks first (the same checks as `vllm-manager doctor`): Linux, at least one visible NVIDIA GPU, Docker API access, a successful short-lived Docker GPU provisioning probe, and a readable/writable Hugging Face cache. Operational `gpu`, `model`, and `cache` commands run a lighter check that starts no containers: the Docker API must answer, and for `gpu` commands and `model start`/`model restart`, `nvidia-smi` must run. Help, version, doctor, settings, and service configuration remain available for diagnosis or repair. A missing local vLLM image is only a warning because Docker can pull it on first use.

Then open:

```text
http://<host>:9090
```

You can also use the helper script:

```bash
./manager.sh start
./manager.sh start 8080
./manager.sh start 8080 --ask-password                     # prompts for the dashboard password
VLLM_MANAGER_PASSWORD='change-me' ./manager.sh start 8080 --host 0.0.0.0
./manager.sh start 8080 --ask-password --no-proxy
./manager.sh start 8080 --ask-password --https
./manager.sh start 8080 --ask-password --monitoring
./manager.sh start 8080 --ask-password --monitoring --monitoring-targets-file monitoring/runtime/vllm-targets.yml
./manager.sh status
./manager.sh stop
./manager.sh restart
```

Logs are written to `vllm-manager.log` when started through `manager.sh`.

When `--monitoring` is set without `--monitoring-targets-file`, a portable/source binary uses `monitoring/runtime/vllm-targets.yml`, the directory `scripts/setup-monitoring.sh` mounts into Prometheus. A packaged binary uses `/var/lib/vllm-manager/monitoring/vllm-targets.yml`.

The dashboard password comes from `VLLM_MANAGER_PASSWORD` or, with `--ask-password` (or automatically for a non-loopback `--host` on a terminal), a hidden prompt. The helper passes it to the binary in the environment, never on its command line. A password given as a positional argument still works but is visible to other users in `ps`, and the helper warns about it.

The helper writes `.vllm-manager.state` (mode `0600`) with the last port, host, no-proxy, HTTPS and monitoring flags and the monitoring targets file, so `./manager.sh restart` reuses them. It does not store the password: set `VLLM_MANAGER_PASSWORD` or pass `--ask-password` when restarting a password-protected dashboard. It records the dashboard's PID in `.vllm-manager.pid` (mode `0600`), and `stop`, `status` and `restart` act only on that process, never on other `vllm-manager` processes such as the systemd service. The helper works from its own directory, so the state, PID and log files sit next to the binary wherever you call it from.

Dashboard mode handles `SIGINT` and `SIGTERM` with a graceful HTTP shutdown timeout, so in-flight API requests get a short window to finish during restarts.

### Systemd

The packaged service runs as the dedicated `vllm-manager` user, uses Docker group access, and writes stdout/stderr to journald:

```bash
sudo vllm-manager service configure --host 127.0.0.1 --port 9090
sudo vllm-manager service configure --https --proxy=false --monitoring
sudo vllm-manager service configure --password-file /root/vllm-manager-password
sudo systemctl enable --now vllm-manager
systemctl status vllm-manager
journalctl -u vllm-manager -f
```

Use `--https=false`, `--proxy=true`, or `--monitoring=false` to reverse boolean settings. Configuration is written atomically to `/etc/vllm-manager/service.env` with restricted permissions. An active service is restarted after a change; an inactive service stays stopped. Add `--no-restart` to suppress the restart.

## Settings

Portable/source runs store settings in `settings.json` under the current working directory. Debian and source-systemd installs use `/var/lib/vllm-manager/settings.json`. `VLLM_MANAGER_CONFIG_DIR` and `VLLM_MANAGER_STATE_DIR` override packaged paths when needed.

```json
{
  "hf_cache": "/mnt/data/models",
  "hf_token": "hf_...",
  "vllm_api_key": "token-...",
  "proxy_users": [
    {
      "username": "alice",
      "api_key": "vllm_...",
      "request_count": 0
    }
  ],
  "server_api_keys": {
    "vllm-model-8080": "vllm_..."
  },
  "enable_cuda_compatibility": false,
  "hf_hub_offline": false,
  "vllm_image": "vllm/vllm-openai:v0.23.0",
  "server_bind_ip": "127.0.0.1",
  "routing_table": {
    "Qwen/Qwen2.5-Coder-7B-Instruct": 8080
  }
}
```

`proxy_users` stores named API keys for `/v1/` proxy clients. Proxied OpenAI-compatible requests must include `Authorization: Bearer <proxy_user_api_key>`. These keys are managed from the Proxy Gateway page.

To set secrets from the CLI without exposing them in `ps`, read them from a file or stdin: `vllm-manager settings set --hf-token-file /path/to/token` or `--vllm-api-key-file -`. The plain `--hf-token` and `--vllm-api-key` flags still work but print a warning.

`hf_cache` is the Hugging Face home directory, not the `hub` directory itself. If a user enters a path ending in `/hub`, the backend normalizes it to the parent directory.

`vllm_api_key` is optional. In proxy mode, the manager passes it to newly created serving containers as the `VLLM_API_KEY` environment variable (kept out of the process command line) and rewrites proxied upstream requests to use it. Outside proxy mode, direct OpenAI-compatible clients must send `Authorization: Bearer <value>` for containers launched with the global key. Existing containers keep the command they were created with; recreate a container to apply a changed key.

`server_bind_ip` is the host address model containers publish their port on outside proxy mode, including every CLI launch. It defaults to `127.0.0.1`. Set `0.0.0.0` (or a specific interface address) to reach models from other machines, and set `vllm_api_key` when you do: without a key those servers accept unauthenticated requests. `vllm-manager doctor` warns about that combination. Existing settings files keep their current value.

`server_api_keys` stores optional per-container API key overrides for containers launched outside proxy mode. The keys are indexed by managed container name and are not used as proxy client keys.

`enable_cuda_compatibility` sets `VLLM_ENABLE_CUDA_COMPATIBILITY=1` on newly created serving containers. `hf_hub_offline` sets `HF_HUB_OFFLINE=1` on newly created serving containers and should only be enabled after required models are cached locally. `vllm_image` is optional and specifies the Docker image name and tag used to run serving containers and model downloads (defaults to `vllm/vllm-openai:v0.23.0`). For `vllm/vllm-openai` images, saving the setting checks that the tag exists on Docker Hub when Docker Hub is reachable; other images are only checked for a valid reference format. Existing containers keep their original environment/image; recreate a container to apply changed settings.

`server_bind_ip` is the default host IP for direct serving containers outside proxy mode. It must be a valid IPv4 or IPv6 address assigned to the server, or a wildcard/loopback address. In proxy mode, serving containers are always bound to `127.0.0.1`.

Example:

```text
/mnt/data/models/hub -> /mnt/data/models
```

The app mounts the configured Hugging Face home into vLLM containers as:

```text
<hf_cache>:/hf_cache
HF_HOME=/hf_cache
```

The Hugging Face cache path can only be changed when no managed vLLM containers exist. This avoids leaving existing containers attached to an old model cache while the UI points to a new one.

## Model Downloads

Downloads run in detached Docker containers using the vLLM image. The backend creates them through the Docker Engine API with settings equivalent to:

```bash
docker run -d \
  --network host \
  -v <hf_cache>:/hf_cache \
  -e HF_HOME=/hf_cache \
  --entrypoint hf \
  <vllm_image> \
  download <model>
```

The UI polls `/api/models/download/progress`, which reports the download container's state (`running`, `succeeded`, `failed` with the exit code and last log lines, or `stopped`) and the bytes on disk. The expected size is the sum of the repo files that will actually be downloaded. When a repo ships `.safetensors`, other weight formats vLLM does not load (`*.bin`, `*.pt`, `*.pth`, ONNX, GGUF and similar) are excluded from the download. An interrupted download is not counted as downloaded; starting it again resumes it.

Before a download starts, the backend checks Hugging Face model size metadata against free space on the configured cache filesystem when that metadata is available. Known insufficient disk space blocks the download; unknown model size is allowed with a warning.

GGUF model downloads are blocked. vLLM's GGUF support is experimental and requires a separate plugin, so the manager only supports standard vLLM-compatible Hugging Face model layouts for downloads and launches.

Only one download operation per model/cache path is allowed at a time.

## Best fit deployment settings

In the **Models → Deploy Server** dialog, select a downloaded model and click **Best fit**. Choose Conversation, Coding, Long documents, or an exact Custom context. Calculate reviews current GPU availability without modifying the form; **Apply settings** fills GPU count/IDs, tensor parallelism, context, and memory utilization. Review the command before deploying.

Context is dynamic: the same 8 GB GPU can receive different suggestions for models with different weights and KV-cache geometry. Purpose ceilings (32K conversation, 64K coding, 128K documents) are preferences, not minimum requirements. Context includes inputs and generated output. Advanced assumptions estimate one full-length request **or** a typical concurrent workload—not every concurrent request at maximum length.

The assistant uses active-snapshot weights and conservative runtime/KV/host reserves. Unsupported architectures, active sliding-window/hybrid attention, multimodal models, explicit compute dtype overrides, CPU offload, pipeline/expert parallelism, speculative decoding, and extra arguments remain manual rather than receiving an unreliable fit claim. It never downloads or switches models, changes security settings, or launches containers during calculation. Proposals are estimates, not reservations or speed guarantees; launch and restart recheck current resources, including the full utilization reservation.

There is no model-recommendation catalog or Best fit CLI command. Manual deployment and command import remain available. See [GPU placement & VRAM](https://vulcanite.github.io/vllm-gpu-manager/docs/guides/gpu-and-vram) for sizing assumptions and limitations.

## Starting A Model

Serving containers are created through the Docker Engine API with bridge networking, explicit port publishing, and the NVIDIA runtime, equivalent to:

```bash
docker run -d \
  --ipc=host \
  --runtime nvidia \
  --gpus <selection> \
  --network bridge \
  -p <host_bind_ip>:<port>:<port> \
  -v <hf_cache>:/hf_cache \
  -e HF_HOME=/hf_cache \
  <vllm_image> \
  --model <model> \
  --host 0.0.0.0 \
  --tensor-parallel-size <gpus> \
  --port <port> \
  --gpu-memory-utilization <mem_util>
```

Tensor parallelism is the default. For a multi-GPU pipeline deployment, the manager emits `--pipeline-parallel-size <gpus>` instead and leaves vLLM's tensor parallel size at its default of `1`.

In proxy mode, the host bind IP is `127.0.0.1`, so browsers and external clients reach the model through the manager's `/v1/` proxy. Outside proxy mode, containers bind on `server_bind_ip` by default, or the per-launch `--bind-ip` value if provided.

Optional launch parameters currently exposed by the UI/API:

- `--max-model-len`
- `--max-num-seqs`
- `--served-model-name`
- `--cpu-offload-gb`
- `--dtype`
- `--tensor-parallel-size` or `--pipeline-parallel-size`
- `--kv-cache-dtype`
- `--tool-call-parser`
- `--enable-auto-tool-choice`
- `--tokenizer-mode`
- `--reasoning-parser`
- `--trust-remote-code`
- `--language-model-only`
- `--moe-backend`
- `--enable-expert-parallel`
- `--speculative-config`
- validated extra vLLM flags imported from a command recipe
- `--api-key` when a global vLLM API key or per-server key is configured

The Deploy Server modal can import `docker run ...` and `vllm serve ...` command recipes. The manager parses supported fields into the normal launch form, ignores manager-owned Docker settings such as ports and cache mounts, blocks unsafe Docker options, and only preserves extra vLLM flags from a curated allowlist.

`--block-size` remains available through the CLI and validated Extra vLLM Args for imported or legacy launch configurations, but it is not shown as a dedicated GUI control.

Outside proxy mode, the CLI accepts a per-launch bind override:

```bash
./vllm-manager model start Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 --gpus 1 --bind-ip 192.168.1.20
```

Managed container restart works for both running and stopped containers. Running containers are restarted through Docker; stopped containers are started with their original image, command, environment, GPU devices, and volume mounts.

Before launching, the backend validates:

- requested port is available
- requested GPU count and GPU IDs are valid
- no active download container is currently downloading the same model
- combined `gpu_memory_utilization` on any selected GPU does not exceed 100%
- downloaded model size can fit in the requested GPU budget
- estimated KV cache can fit for the requested or default max context length
- KV heads are compatible with the requested tensor parallel size for generic GQA/MQA models when config data is available; this tensor-only check is skipped for pipeline mode
- known FP8 quantized models only run on selected GPUs with compute capability 8.9 or newer

## Monitoring

Monitoring is optional. The helper script sets up Grafana, Prometheus, and NVIDIA DCGM exporter with Docker Compose:

```bash
./scripts/setup-monitoring.sh
```

The setup prompts for Grafana admin username/password, Grafana bind IP/port, HTTPS mode, and certificate handling. Grafana is the only service exposed on the selected network IP. Prometheus and DCGM exporter bind to `127.0.0.1` by default.

The setup downloads pinned revisions of [NVIDIA DCGM Dashboard 22515](https://grafana.com/grafana/dashboards/22515-nvidia-dcgm-dashboard/) and [vLLM Metrics Dashboard 25263](https://grafana.com/grafana/dashboards/25263-vllm-metrics/), then normalizes their Prometheus datasource UID. Dashboard JSON is not bundled in the repository or release packages.

Start the dashboard with monitoring target sync enabled:

```bash
./vllm-manager --dashboard --port 9090 --monitoring --monitoring-targets-file monitoring/runtime/vllm-targets.yml
```

When `--monitoring` is set, the dashboard mirrors running managed vLLM containers into the Prometheus file-SD target file. Stopped or removed containers are removed from the target file, but history remains in the named `vllm-manager-prometheus-data` volume. Grafana state is stored in `vllm-manager-grafana-data`. Neither volume is removed automatically.

For a Debian or source-systemd installation, run `sudo /usr/share/vllm-manager/scripts/setup-monitoring.sh` or `sudo /usr/local/share/vllm-manager/scripts/setup-monitoring.sh`. The monitoring state is written under `/var/lib/vllm-manager/monitoring`.

## Deleting Cached Models

Cached model deletion removes the Hugging Face hub model directory through an Alpine container mounted at the configured cache hub path.

Deletion is blocked when:

- the model is currently being downloaded
- a managed serving container references that model
- the resolved model path would escape the configured Hugging Face hub directory

## API

All APIs are under `/api`.

| Method | Path                                   | Description                                                               |
|--------|----------------------------------------|---------------------------------------------------------------------------|
| `GET`  | `/auth/status`                         | Return whether dashboard authentication is required and satisfied.        |
| `POST` | `/auth/login`                          | Create a browser session when `VLLM_MANAGER_PASSWORD` is configured.      |
| `POST` | `/auth/logout`                         | Clear the browser session cookie.                                         |
| `GET`  | `/settings`                            | Read HF cache path, secret status, cache disk usage, and system RAM usage. |
| `POST` | `/settings`                            | Save HF cache path and optionally update or clear stored secrets.          |
| `GET`  | `/settings/vllm-api-key`               | Reveal the stored global vLLM API key.                                    |
| `GET`  | `/audit-logs`                          | Return recent manager audit events.                                       |
| `GET`  | `/proxy-users`                         | List proxy API key users and request counts.                              |
| `POST` | `/proxy-users`                         | Create a proxy API key user.                                              |
| `GET`  | `/proxy-users/key?username=<name>`      | Reveal a proxy user's API key.                                            |
| `POST` | `/proxy-users/revoke`                  | Revoke a proxy API key user.                                              |
| `GET`  | `/routing`                             | Read the traffic routing table mapping models to local container ports.   |
| `POST` | `/routing`                             | Save the traffic routing table.                                           |
| `GET`  | `/gpus`                                | Return parsed NVIDIA GPU status from `nvidia-smi`.                        |
| `GET`  | `/models/active`                       | List managed vLLM serving containers.                                     |
| `GET`  | `/models/server-api-key`               | Reveal a non-proxy per-server API key by container name.                  |
| `GET`  | `/models/downloaded`                   | List cached Hugging Face models and local size/KV metadata.               |
| `GET`  | `/models/info?model=<id>`              | Fetch model metadata from the Hugging Face API.                           |
| `POST` | `/models/download`                     | Start a background model download container.                              |
| `GET`  | `/models/download/progress?model=<id>` | Return download state and cached byte count for a model.                  |
| `GET`  | `/models/logs?container_id=<id>`       | Return recent logs for a managed container.                               |
| `GET`  | `/models/logs/stream?container_id=<id>` | Stream container logs as server-sent events.                              |
| `POST` | `/models/import-command`               | Parse a pasted Docker/vLLM command into deploy form fields and safe extra args. |
| `POST` | `/models/start`                        | Start a vLLM serving container.                                           |
| `POST` | `/models/stop`                         | Stop a serving container by port.                                         |
| `POST` | `/models/restart`                      | Restart a running managed container or start a stopped one by container ID. |
| `POST` | `/models/remove`                       | Remove a managed stopped container by container ID.                       |
| `POST` | `/models/downloaded/delete`            | Delete a cached model directory.                                          |
| `POST` | `/models/best-fit`                     | Propose deployment settings for a selected cached model without launching it. |

### Proxy Gateway

In dashboard mode, the manager provides a built-in reverse proxy gateway on `/v1/` unless started with `--no-proxy`. You can point your OpenAI-compatible clients directly to the manager. It authenticates each request with a proxy user API key, inspects the incoming JSON payload (e.g. `{"model": "..."}`), looks up the configured routing table, and forwards the request to the correct underlying vLLM container port.

The active model UI can restart existing model servers and remove stopped containers. Removal is disabled while a container is active.

## Security

This is an internal utility. It provides:

- Optional single-password dashboard authentication for the web UI and JSON APIs
- Optional self-signed HTTPS termination on the dashboard port with `--https` (certificate auto-generated on first TLS run)
- Request-level `Authorization: Bearer <proxy_user_api_key>` for `/v1/` proxy endpoints

Anyone who can access the web interface can inspect GPU state, start and stop model containers, trigger model downloads, delete cached models, and use configured Hugging Face or vLLM API keys indirectly.

The `vllm-manager` service account is added to the Docker group. Docker group membership is effectively root-equivalent; only trusted administrators should control the service configuration or account.

## License

vLLM Manager is licensed under the [Apache License 2.0](LICENSE). It permits commercial and private use, modification, and redistribution while preserving copyright/license notices and providing an express patent grant. Dependency licenses are checked in CI, and their license texts are reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), generated by `scripts/gen-notices.sh` (CI fails if it is stale).
