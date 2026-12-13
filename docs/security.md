---
title: Security Model
sidebar_label: Security
sidebar_position: 5
---

# Security Model

Security principles, isolation boundaries, authentication mechanisms, and operational best practices.

---

## 1. Threat Model & Isolation Boundaries

vLLM GPU Manager is designed for **internal infrastructure operations** on trusted networks.

```mermaid
graph LR
    subgraph Trusted Network
        Admin[Administrator]
        App[Internal App]
    end

    subgraph Host Server
        Proxy[OpenAI Proxy :9090]
        vLLMDaemon[vLLM Manager Daemon]
        DockerGroup[Docker Group (Root-equivalent)]
        Containers[vLLM Containers]
    end

    Admin -->|Dashboard Auth Session| vLLMDaemon
    App -->|Bearer Proxy Token| Proxy
    Proxy --> Containers
    vLLMDaemon --> DockerGroup
```

> [!WARNING]
> The `vllm-manager` service account belongs to the `docker` group. Docker socket access is effectively root-equivalent on Linux systems. Never expose unauthenticated dashboard ports to public untrusted networks.

---

## 2. Authentication & Credential Handling

### Dashboard Web Authentication
- When `VLLM_MANAGER_PASSWORD` is configured, the web UI and all `/api/*` endpoints require an authenticated session.
- Each login mints a unique 256-bit session token stored server-side with a 24-hour expiry. Logout deletes that token, so a stolen cookie cannot be reused after sign-out.
- Login is rate-limited to five failed attempts per client IP per minute (`429 Too Many Requests`).
- Session verification looks up the cookie against the in-memory session table. Sessions do not survive a dashboard restart.
- Without a password, the dashboard refuses to bind to a non-loopback address unless `--insecure-no-auth` (or `VLLM_MANAGER_INSECURE_NO_AUTH=true`) is set.
- Without a password, `/api/*` only answers requests whose `Host` is `localhost`, an IP address, or a name in `VLLM_MANAGER_ALLOWED_HOSTS`. This blocks DNS rebinding, where a web page points its own hostname at `127.0.0.1` to reach a local dashboard.
- Browser requests to `/api/*` are accepted only from the dashboard's own origin (exact `host:port`) or an origin listed exactly in `VLLM_MANAGER_ALLOWED_ORIGINS`. Other `localhost` ports are not trusted: ports don't separate sites for cookies, so a page on another local port would otherwise get credentialed access. State-changing requests (anything but `GET`, `HEAD`, `OPTIONS`) must carry a matching `Origin` or `Referer`, so a plain form POST from another site cannot act on a password-less dashboard.
- The dashboard password is not hashed. In systemd installations it is stored in `/etc/vllm-manager/service.env` (mode `0640`); the `manager.sh` helper takes it from `VLLM_MANAGER_PASSWORD` or a prompt and passes it in the environment, never storing it. Treat `service.env` as a secret.

### Proxy Client Tokens
- The `/v1/` OpenAI proxy gateway verifies `Authorization: Bearer <proxy_api_key>`.
- Invalid or revoked tokens return `401 Unauthorized` immediately without forwarding requests to model containers.

---

## 3. Secret Redaction

Redaction is applied at specific points rather than to every log line:

- **API error logs** pass through [`redactSensitive`](https://github.com/Vulcanite/vllm-gpu-manager/blob/master/http_helpers.go#L45), which scrubs `HF_TOKEN=`, `hf_token=`, `VLLM_API_KEY=`, `VLLM_MANAGER_PASSWORD=`, `--api-key` values, and `-H "Authorization: ..."` arguments.
- **Docker API operation logs** redact `HF_TOKEN=` and `VLLM_API_KEY=` environment values and `--api-key` arguments before logging container commands.
- **Model server bind address**: directly exposed model containers (all CLI launches, and dashboard launches with `--no-proxy`) publish on `server_bind_ip`, which defaults to `127.0.0.1`. Binding to a non-loopback address without a vLLM API key exposes an unauthenticated inference server to the network; `vllm-manager doctor` warns about it.
- **Container privileges**: serving containers get a private 16 GiB `/dev/shm` (`--shm-size`) instead of the host IPC namespace. When `hf_hub_offline` is on, the Hugging Face cache is mounted read-only into serving containers (vLLM only reads a fully cached model offline; `trust_remote_code` modules go to `/tmp/hf_modules` inside the container). With `hf_hub_offline` off, vLLM may download missing files at start, so the cache stays read-write. Download containers always mount it read-write.
- **Cache path**: `hf_cache` must be an absolute path and may not be `/`, a top-level system directory (`/etc`, `/usr`, `/bin`, `/sbin`, `/lib*`, `/boot`, `/proc`, `/sys`, `/dev`, `/var`, `/root`, `/home`) or a home directory itself, because it is bind-mounted into containers and model deletion acts inside it.
- **Process listings**: the vLLM API key is passed to model containers as the `VLLM_API_KEY` environment variable, not as `--api-key` on the command line, so it doesn't appear in host `ps` output. Readiness probes call the published host port from the manager process; for containers without a host port, the `docker exec curl` probe reads the `Authorization` header from stdin. Environment values remain visible to `docker inspect`, which requires Docker access (root-equivalent). Download containers, which carry `HF_TOKEN`, are removed as soon as their result has been read.
- **Audit log parameters** drop keys that look like secrets (`*api_key*`, `token`, `*_token`, and similar) before the event is written to `audit.log` (mode `0600`).

Free-form error text stored in audit events is not passed through `redactSensitive`.

---

## 4. Path Traversal & Escape Prevention

Hugging Face cache deletion requests verify:
1. The target model directory cannot contain null bytes (`\x00`).
2. The resolved target path must reside strictly inside the root Hugging Face hub directory (`filepath.Dir(modelPath) == hubPath`).
3. Model deletions are executed inside an ephemeral unprivileged `alpine` container with the hub directory as its only volume mount.
