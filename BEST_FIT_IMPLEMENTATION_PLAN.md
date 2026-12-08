# Best fit deployment — implementation plan and tracker

Status: **IMPLEMENTED — automated gates and one-model single-GPU smoke test pass; broader hardware and manual visual acceptance pending**
Branch: `feature/dynamic-best-fit`
Created: 2026-12-08
Scope: replace the static model catalog with an optional, hardware-aware Best fit assistant in the existing deployment dialog.

## 1. Agreed product decisions

- Remove the Recommended page, catalog, recommendation API, and old recommendation CLI command directly. No migration, redirects, deprecated aliases, or replacement CLI command.
- Preserve manual deployment, command import, command review, and launch/restart safeguards.
- Best fit configures a **selected downloaded model**; it does not discover, rank, download, or silently substitute models.
- Hardware and model metadata determine feasible capacity. Purpose selects a useful preferred range, not a universal minimum.
- Best fit proposes settings; only **Apply settings** changes the form. Calculation never starts/stops containers or reserves resources.
- No automatic precision changes, CPU offload, remote-code execution, security changes, or speculative-decoding changes.
- Estimates are not performance benchmarks, capacity guarantees, or GPU reservations. Revalidate at launch.
- Deliver integrated production code and tests, not a separate prototype or mock application.

## 2. Tracker rules

Task states: `TODO`, `IN_PROGRESS`, `BLOCKED`, `DONE`.

1. Claim a task by entering its owner and changing its state before editing implementation files.
2. Check an acceptance box only after verifying it. A task is DONE only with test/review evidence recorded below.
3. If blocked, record the dependency or missing capability; do not mark a skipped check as passed.
4. Workers own the files listed below. Shared-file edits go through the integration owner.
5. Each worker reports task IDs, changed files, commands/results, and blockers. The integration owner serializes tracker updates (or workers edit only their assigned task sections).
6. Do not commit build outputs, modify runtime settings/secrets, or reformat unrelated code. Do not remove unrelated user changes.
7. Record changed contracts/policies in the decision log before dependent workers proceed.

### Workstream ownership

| Stream | Owner slot | Primary files | Shared-file rule |
|---|---|---|---|
| A: sizing evaluator | backend-sizing | `api/docker_vram.go`, new `api/model_sizing.go`, dedicated sizing fixtures/tests; weight-size helpers in `api/docker_cache.go` if needed | Coordinate launch-call-site edits with integration owner |
| B: planner | backend-planner | new `api/best_fit.go`, planner tests | Consume A's evaluator; do not create another estimator |
| C: deployment UI | frontend | new `frontend/src/components/launch/BestFitPanel.jsx`, UI helpers/tests; targeted deployment form/page changes | Integration owner handles `frontend/src/lib/api.js` and shared CSS edits |
| D: catalog retirement | catalog-removal | `api/recommend.go`, `api/recommend_test.go`, `api/data/recommend_models.json`, `frontend/src/pages/RecommendedModels.jsx`, `cli.go`, related CLI tests | Integration owner removes API/navigation/route/helper references |
| E: integration/release | coordinator | `dashboard.go`, HTTP tests, `frontend/src/App.jsx`, `frontend/src/components/Layout.jsx`, `frontend/src/lib/api.js`, `frontend/src/index.css`, launch call sites, README/docs, this tracker | Sole owner of cross-stream glue and final validation |

Execution: coordinator completed these streams sequentially because this session exposes no parallel-agent dispatch tool. Independent verification commands ran in parallel; no subagent work is claimed.

## 3. Execution order and gates

```text
P0 baseline + contract freeze
   ├── A: shared sizing evaluator ──> B: planner integration
   ├── B: pure selection policy against agreed evaluator interface
   ├── C: production UI against agreed API contract
   └── D: catalog retirement
A + B + C + D ──> E: HTTP/UI wiring + regression checks
                         └── production acceptance + real-GPU calibration
```

B may develop deterministic policy tests in parallel with A, but cannot finalize using a second memory calculation. C may use test fixtures, but no mock result path ships in production. If parallel agent tools are unavailable, execute the same tasks sequentially; do not claim parallel work occurred.

## 4. Product and calculation contract (freeze in P0)

### Frozen implementation decisions (P0)

- Backend contracts live in `api/best_fit.go`; memory requirement types in `api/model_sizing.go`.
- Runtime reserve: max(1 GiB, 5% total); host reserve: max(256 MiB, 3% total); KV allocator slack: 10%, 16-token rounding, and at least 1 GiB pool.
- Automatic utilization: 0.05–0.90 in increments of 0.01. The entire reservation must fit current free memory minus host headroom, and managed committed fractions must permit it.
- Search: at most 64 visible GPUs, homogeneous-group prefixes rather than an exponential subset search. Maximize practical context up to the purpose ceiling, then prefer fewer GPUs, lower utilization, stable placement ordering. This is explicitly bounded, not a global-optimum claim.
- Strict supported architecture families: standard dense llama/qwen2/qwen3/mistral/gpt_neox/opt/bloom; active sliding windows, hybrid/MLA, unknown quantization/runtime layouts remain manual. Explicitly disabled sliding windows are allowed.
- Supported weight layouts: active-snapshot safetensors or PyTorch model files/complete shards/indexes. Manual launches retain the existing cache-size fallback for nonstandard layouts.
- Compute dtype overrides, extra args, offload, speculative decoding, pipeline/expert and multimodal overrides remain manual. FP8 choices are never automatic and must pass every-device compatibility checks.
- Production test approach: Vitest/React Testing Library/jsdom dev dependencies; no new runtime dependencies.

### Inputs and defaults

- Purposes: `conversation`, `coding`, `documents`, `custom`.
- Initial soft context ceilings: conversation 32,768; coding 65,536; documents 131,072 tokens. These are tunable policy, not model capability claims or minimums.
- Practical tiers: 2,048; 4,096; 8,192; 16,384; 32,768; 65,536; 131,072; 262,144. The model's configured maximum is also evaluated when at least 2,048 and within the purpose ceiling. Exact Custom requests are evaluated even when not on this ladder.
- Custom requires a positive integer target; do not silently clamp its requested value. Report model or memory limits explicitly.
- Default assumption: one full-length request. Advanced usage accepts expected concurrent requests and typical **total live tokens per request**, including output; validate these together.
- GPU mode: automatic placement or an explicitly constrained GPU set. Preserve deliberate pinning by default. Evaluate actual IDs, not assumed contiguous indices.
- Relevant existing launch settings form constraints, not permission to overwrite them. Unhandled advanced settings produce an uncertainty/unsupported result rather than a confident recommendation.
- Context tiers below 2K are not automatically recommended; if only those fit, explain that no practical automatic tier fits. Manual deployment remains available.

### Selection policy

1. Obtain one request-scoped snapshot of GPUs, managed allocations, model snapshot metadata, and relevant configuration.
2. Generate compatible placements within constraints, with bounded search and deterministic tie-breaking. Never enumerate an unbounded power set.
3. Evaluate per-GPU weights, KV requirements, runtime reserve, physical free memory, utilization budgets, and committed allocations through the shared evaluator.
4. For ordinary purposes, maximize the practical context tier up to the soft ceiling; do not sacrifice the largest viable tier merely to save a GPU. Among candidates meeting the same workload/context, prefer fewer suitable GPUs, adequate headroom, and stable deterministic placement. GPU load/topology can be secondary preferences, not invented speed estimates.
5. For Custom, prefer the exact target; if unavailable, propose a lower tier only as an explicit fallback. Model-limit and memory-limit explanations remain distinct.
6. Choose utilization jointly with placement and context: sufficient budget plus reserve, within the automatic policy ceiling (initially the existing 0.9 default), current allocations, and physical availability. Do not blindly set 0.9 or 1.0.
7. Default to the existing weight/KV precision and no new offload. Do not assume weight quantization implies FP8 KV support.
8. Return one primary proposal and explanations; optional alternatives must be explicitly enabled, validated, and separately accepted. No alternate-model catalog.

### Memory semantics and uncertainty

- Per-GPU usable capacity must satisfy both physical availability and allocation policy. Existing committed fractions and observed free bytes are independent constraints; do not subtract the same allocation twice.
- Check vLLM's proposed utilization reservation against available memory, not just weights + requested KV. Lower `max_model_len` does not itself lower vLLM's reserved memory.
- Use active-snapshot loadable weights, not the entire cache directory; handle symlinks, alternate formats, incomplete downloads, duplicate revisions, and missing files deliberately.
- Reserve runtime/activation/graph/headroom bytes separately from weight margin. Specify and test the reserve policy in P0; do not present uncalibrated constants as universal guarantees.
- Standard attention KV estimates must not be blindly applied to MLA, hybrid/recurrent/sliding-window architectures, or pipeline placements. Support explicitly or label unassessable.
- Use the configured maximum context conservatively. RoPE metadata does not change KV geometry or cause rejection, and scaling factors are not applied again. Never automatically extend context beyond the configured limit.
- For advanced concurrency, estimate token demand at least as `max(full_context, concurrent_requests × typical_total_tokens)` with allocator overhead. This models one maximum-length request OR the stated typical concurrent workload; it does not promise simultaneous full-length requests or a full-length request plus all typical requests.
- Report context and workload feasibility separately. `max_num_seqs` is only a scheduler limit, not proof of memory capacity or throughput.
- Multimodal inputs, speculative models, explicit dtype overrides, expert/pipeline options, and extra args must be considered or explicitly rejected for automatic sizing. Never erase them to make an estimate succeed.
- Unknown/unsupported inputs must not produce a green fit result. Preserve the manual path and existing safety behavior; document intentional validation changes and test them.

### API boundary

Proposed endpoint: `POST /api/models/best-fit`, protected by existing dashboard API authentication.

Request fields: model ID, purpose, optional exact context target, GPU mode/IDs, relevant launch constraints, optional concurrency and typical-token assumptions. Validate integer ranges, identifiers, enum values, and request size. No client-supplied cache path or shell commands.

Response fields (freeze exact Go/JSON definitions before parallel integration):

- `status`: `recommended`, `limited_context`, `requested_target_not_met`, `cannot_fit`, or `cannot_estimate`.
- `proposal`: nullable, allowlisted launch-field patch (GPU count/IDs, parallelism, memory utilization, context; scheduler limit only when explicitly proposed and reviewed).
- `targets`: requested/preferred context, proposed context, and separate context/workload outcomes.
- `assumptions`: full-length and concurrency sizing basis, policy version.
- `resources`: per-GPU budgets, weights, KV, reserve, and headroom estimates.
- `reasons`, `warnings`, limiting factors, and supported estimation confidence.
- `calculated_at` and input fingerprint/normalized input identity for stale-result handling. This is not a reservation token.

No-feasible-fit/uncertain metadata are normal structured outcomes with no applicable proposal. Malformed requests are 4xx; unavailable GPU/Docker integrations have distinguishable operational failures, not fake zero-capacity results. Guard against zero-weight or missing-metadata paths becoming successful proposals.

## 5. Task tracker

| ID | Task | Depends on | Owner | State |
|---|---|---|---|---|
| P0 | Baseline, policy decisions, exact interfaces | — | coordinator | DONE |
| A1 | Active-snapshot weights and supported metadata | P0 | coordinator | DONE |
| A2 | Shared structured evaluator and preflight adapter | A1 | coordinator | DONE |
| A3 | Sizing and existing-preflight regression tests | A2 | coordinator | DONE |
| B1 | Deterministic placement/context/utilization policy | P0; finalize after A2 | coordinator | DONE |
| B2 | Planner outcomes, explanations, snapshot collection | A2, B1 | coordinator | DONE |
| B3 | Planner edge cases and bounded-search tests | B2 | coordinator | DONE |
| C1 | Inline Best fit UI and result presentation | P0 | coordinator | DONE |
| C2 | Safe apply, constraints, stale-response handling | C1 | coordinator | DONE |
| C3 | UI state/helper tests and accessibility checks | C2 | coordinator | DONE |
| D1 | Remove catalog engine, page, old CLI and tests | P0 | coordinator | DONE |
| E1 | HTTP endpoint and contract/security tests | A2, B2 | coordinator | DONE |
| E2 | Wire UI; remove shared catalog references | C2, D1, E1 | coordinator | DONE |
| E3 | Update documentation and roadmap | E2 | coordinator | DONE |
| V1 | Automated regression, build, and review gates | A3, B3, C3, E3 | coordinator | DONE |
| V2 | Real-GPU acceptance and estimate calibration | V1 | coordinator | IN_PROGRESS |
| V3 | Manual mobile/visual and screen-reader acceptance | V1 | unassigned | TODO |

### P0 — baseline and contract gate

- [x] Read current launch, restart, metadata, GPU-allocation, and API validation paths; confirm graph findings against source.
- [x] Record baseline test/lint/build results and pre-existing failures separately.
- [x] Freeze exact evaluator types and API request/response schemas, including statuses and error semantics.
- [x] Specify runtime reserve, automatic utilization range/rounding, placement search bound, and tie-break ordering.
- [x] Document supported estimator architectures and treatment of unsupported advanced settings.
- [x] Confirm default profile policy and proposal allowlist; assign workers and release ownership locks.

### A — evaluator acceptance

- [x] Active-snapshot weight counting excludes duplicate revisions and irrelevant formats; missing/incomplete weights are not a fit.
- [x] Context metadata and KV estimates carry explicit completeness/support information.
- [x] Evaluator returns per-GPU breakdown and structured failures without performing Docker mutations.
- [x] Physical availability, reservation budget, committed allocations, and reserves are all enforced without double-counting.
- [x] Launch and relevant restart preflights use the shared calculation; existing validation behavior remains tested.
- [x] Tests cover integer overflow, dtype, KV-head replication/divisibility, model limits, offload constraints, unsupported architectures, missing config, mixed GPU sizes, and zero/missing resources.

### B — planner acceptance

- [x] Same GPU can receive different context recommendations for different model weights/KV costs.
- [x] Synthetic 8 GiB fixture produces a practical lower tier when that tier fits, not a hard-coded 256K failure or universal 8 GB mapping.
- [x] Automatic and pinned placement respect real IDs, compatibility, current workloads, and per-device bottlenecks.
- [x] Custom exact target, soft-ceiling tiers, fallback, no-fit, and uncertainty outcomes are deterministic and explained.
- [x] Utilization is chosen jointly with context; scheduler/concurrency assumptions are explicit and independently evaluated.
- [x] Planner never changes precision/offload/security or calls start/stop/download operations.
- [x] Candidate search is bounded; ties, large target values, and unavailable host integrations are tested.

### C — UI acceptance

- [x] Inline purpose, automatic/pinned GPU choice, Custom context, and optional advanced workload controls.
- [x] Button disabled without a selected downloaded model/usable GPU; clear loading, failure, uncertainty, and retry states.
- [x] Display exact token counts, assumptions, context/workload outcomes, limiting reasons, per-GPU estimates, and calculation time.
- [x] Calculate leaves form unchanged; Apply updates only the displayed allowlisted fields in one state update.
- [x] Preserve keys, ports, binding, parsers, precision, offload, extra args, and unrelated deliberate settings.
- [x] Abort/ignore old responses on input changes, repeated clicks, close/unmount, or selected-model changes; changed sizing inputs invalidate the proposal.
- [x] Manual changes, command import, edit-server behavior, cancel/back, and command review remain correct.
- [x] Handle edit-server allocation context explicitly: do not treat a running server's memory as already free or exclude it without validated lifecycle semantics.
- [x] Keyboard interaction, labelled control/ARIA semantics, loading announcements, apply-disabled states, and dynamic form integration tested in jsdom; responsive styles added. Actual visual/mobile and screen-reader review is tracked separately as V3 below.

### D/E — retirement and integration acceptance

- [x] Remove page/catalog/engine and recommendation-only tests/helpers; verify helper functions are not shared before deleting.
- [x] Remove old CLI registration/implementation; update help/tests without adding a Best fit CLI command.
- [x] Remove navigation, route, frontend API helper, backend route, and dead catalog-specific styles through the integration owner.
- [x] No migration, redirect, deprecation shim, daily refresh service, new model catalog, or generated mock output remains.
- [x] New endpoint follows existing auth/error/request conventions and has method, payload, unauthorized, operational-failure, and read-only tests.
- [x] Existing start endpoint revalidates actual resources even after a valid proposal; never trusts client proposal status.
- [x] README, API reference, deployment guide, architecture/roadmap and relevant CLI docs match the shipped behavior.

## 6. Verification and release gates

Record commands and outcomes in the evidence log; baseline failures require attribution, not silent exclusion.

- [x] `go test ./...`
- [x] `go test -race ./...` where the environment supports it; record any limitation.
- [x] `go vet ./...`
- [x] `npm --prefix frontend run lint`
- [x] `npm --prefix frontend run build`
- [x] Frontend tests: Vitest + React Testing Library/user-event + jsdom; `npm --prefix frontend test` passes 29 tests covering helpers, panel interaction, and the real deployment dialog.
- [x] `npm run docs:build` after documentation changes.
- [x] Production binary equivalent: frontend build, `go test ./...`, then `CGO_ENABLED=0 go build -trimpath -o /tmp/vllm-manager-best-fit .` passes. Generated outputs are ignored, not added to the change.
- [x] Source-only search confirms retirement references are gone; ignore historical graph/build outputs and unrelated uses of the word "recommend".
- [x] Diff review: no unrelated changes, secrets, settings mutations, weakened validation, runtime downloads, or hidden prototype branches.

### Real-GPU gate (requires explicit permission before creating containers)

- [x] Record GPU model/VRAM, driver, vLLM image, model revision, and relevant settings: see `BEST_FIT_HARDWARE_VALIDATION.md`.
- [ ] Complete small-memory boundary coverage with real larger models. The cached Qwen 0.5B model starts and serves at 32K / 0.38 on the 8 GB GPU; above-model-limit fallback is verified. Larger-weight/VRAM boundary cases remain synthetic-only.
- [x] Multi-GPU hardware is not available; placement remains synthetic-tested, not hardware-validated.
- [x] Compare one-model estimates with startup KV capacity: 1 GiB minimum KV pool estimated; 1.15 GiB / 100,496 tokens reported by vLLM. Runtime constants unchanged; broader calibration is not claimed.
- [x] Check a running server's managed GPU allocation: stale 0.87 proposal is rejected after starting the 0.38 test server, and recalculation returns `cannot_fit`.
- [x] Verify `/v1/models` readiness and successful chat completion, remove only test containers, stop the isolated dashboard, and confirm memory is released.

V2 is partially complete on the available single GPU; broader boundary/architecture coverage remains pending. Do not call the feature hardware-validated or fully production-accepted until the applicable real-GPU checks have evidence. Lack of GPU access is a reported release limitation, not a passing test.

### V3 — manual visual/accessibility gate

- [ ] Inspect the actual dialog at desktop and narrow mobile widths, including long explanations and expanded resource details.
- [ ] Check a real screen reader and visible focus/focus-trap behavior as controls/results appear.
- [ ] Verify dark/light themes and cancellation/back behavior interactively.

These interactive checks were not performed in this session. Automated keyboard/ARIA and deployment interaction coverage passes, but is not represented as visual or assistive-technology certification.

## 7. Evidence log

| Task | Owner | Verification performed | Result / remaining issue |
|---|---|---|---|
| Plan/P0 | coordinator | Baseline `go test ./...`, frontend lint/build passed before edits | Contract/reserve/placement/test policies frozen above; no parallel-agent tool available |
| A1–A3 | coordinator | `go test ./api` and full suite | Active revision/symlink/format/shard tests; missing/empty/escaping weights; KV/weight overflow; dense/inactive-window metadata; unsupported layouts; existing VRAM regressions pass |
| B1–B3 | coordinator | Planner unit tests and host-snapshot tests | Synthetic 8 GiB/4 GiB-weight model gets 8K; smaller weights/KV geometry get larger context; exact targets, two-GPU tiers, pinned IDs, paused allocations, physical reservation, FP8/BF16 capability, concurrent demand and bounded/deterministic search pass |
| C1–C3 | coordinator | `npm --prefix frontend test` | 29 tests pass: allowlisted Apply, retries, stale response/abort, keyboard controls, concurrency validation, actual deployment dialog and command review; Enter in assistant inputs cannot submit deployment |
| D1/E2 | coordinator | Source-only retirement search and compiled `model --help` | Catalog/page/API/nav/route/helper/CLI removed; no new CLI command or migration; manual paths retained |
| E1 | coordinator | HTTP method/body/unknown fields/trailing data/auth/error tests | New endpoint is authenticated/read-only; malformed requests 400, operational integration failures 500, no-fit structured responses preserved |
| E3 | coordinator | `npm run docs:build` | README, deployment/VRAM/architecture/API/CLI docs and roadmap updated; docs build passes |
| V1 | coordinator | `go test ./...`; `go test -race ./...`; `go vet ./...`; frontend test/lint/build; docs build; `git diff --check` | All pass. Production Go binary built at `/tmp/vllm-manager-best-fit`; output artifacts remain untracked/ignored |
| V1 dependency review | coordinator | Compared `npm audit --json` against original frontend lockfile in isolated temporary directory | 16 advisories in both original and updated trees (4 moderate, 11 high, 1 critical); pre-existing dependency debt, not fixed by unrelated upgrades in this feature |
| V2 | coordinator | Actual offline launch using Best fit, startup KV logs, inference, allocation/rejection API checks, and cleanup | Qwen 0.5B served at 32K / 0.38 on RTX 4060; vLLM reports 100,496 KV tokens. Busy allocation handling fixed and regression-tested. See `BEST_FIT_HARDWARE_VALIDATION.md`; broader hardware coverage pending |
| V3 | unassigned | Not performed | Manual visual/mobile and real screen-reader checks pending; automated semantics/keyboard coverage is not a substitute |
| PR18 review fixes | coordinator | Regression tests reproduced all three findings before fixes; Go tests/race/vet, all 29 frontend tests, lint, frontend/docs builds passed afterward | RoPE metadata no longer blocks sizing; configured model maximum is a candidate; CPU offload uses launch normalization in the backend and is trimmed in the frontend |

Append one entry per completed task or blocked verification. Include concise command output summaries, not only "tests pass".

## 8. Decision / blocker log

| Date | Item | Decision / blocker | Impact |
|---|---|---|---|
| 2026-12-08 | Product scope | Direct catalog removal; no migration and no new CLI parity | D/E scope fixed |
| 2026-12-08 | Capacity policy | Dynamic per-model sizing; purpose ceilings are preferences | A/B contract |
| 2026-12-08 | Accuracy | Current cache-size proxy and generic KV estimates need explicit handling | A precedes final B integration |
| 2026-12-08 | Frontend tests | Added Vitest + React Testing Library/user-event + jsdom, all dev-only | C/V1 complete |
| 2026-12-08 | Runtime reserve and API types | Frozen policy above; exact types implemented in `api/best_fit.go` | P0 complete |
| 2026-12-08 | Execution | Implemented sequentially on feature branch; no subagents dispatched | Automated work complete |
| 2026-12-08 | Launch safety | Added full reservation vs free-memory recheck; adjusted old offload fixture to a physically available utilization | Intentional safety correction, regression-tested |
| 2026-12-08 | Real GPU | Docker enabled; isolated Qwen 0.5B launch and inference passed on RTX 4060 after fixing server/download classification | V2 single-model smoke test complete; broader calibration pending |
| 2026-12-08 | Visual acceptance | Manual mobile/real screen-reader review not performed | V3 TODO |
| 2026-12-08 | Dependency debt | Original and new lockfiles report the same 16 advisories | Existing vulnerabilities remain disclosed |
| 2026-12-08 | PR18 review | Removed blanket RoPE exclusion without extending configured context; added native context candidates and shared offload normalization | Three review findings fixed and regression-tested |

| 2026-12-08 | Live-test bug | Running server model labels incorrectly triggered download blocking; reuse filtered download helper | Fixed with six regression cases and successful real-GPU rerun |

## 9. Definition of done

- [ ] All implementation tasks completed with evidence; blockers resolved or explicitly documented as release limitations.
- [x] Catalog removed across supported product surfaces with no compatibility additions.
- [x] Best fit works through the actual deployment dialog and shared backend evaluator (automated integration tests).
- [x] Small-memory fixture tests receive conservative proposals when feasible; unsupported cases return no applicable proposal. One-model single-GPU smoke test also passes; broader hardware acceptance remains V2.
- [x] No proposal bypasses launch safeguards or overwrites unrelated configuration; reservation checks were strengthened.
- [x] Automated gates pass; real-GPU and visual acceptance status is explicit. Existing npm advisories recorded above.
- [x] Tracker updated with final files, tests, decisions, and remaining limitations for handoff.
