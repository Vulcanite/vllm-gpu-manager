---
title: GPU placement & VRAM
sidebar_position: 3
---

# GPU placement & VRAM

vLLM reserves its GPU memory when it starts. If the weights and KV cache do not fit, the container fails during start-up, often after minutes of loading. The manager estimates the memory first and refuses launches that will not fit.

<div className="diagram-container">
  <img src="/vllm-gpu-manager/img/diagrams/vram-preflight-engine.png" alt="How the VRAM check works" />
  <div className="diagram-caption">Weights and KV cache are estimated per GPU and checked against free memory and the memory fraction.</div>
</div>

## How memory is estimated

Per GPU:

```text
memory_per_gpu = (weights / num_gpus × 1.08) − cpu_offload + kv_cache
```

- **Weights**: prefer loadable weights from the active Hugging Face snapshot, following symlinks and avoiding duplicate revisions/alternate formats. Manual launches retain the previous cache-size fallback for nonstandard layouts. A model that is not cached cannot be launched.
- **1.08**: an 8% weight-estimation margin. Best fit adds a separate conservative runtime reserve; this margin alone is not a calibrated activation/graph estimate.
- **CPU offload**: `--cpu-offload-gb` is subtracted from the GPU share.
- **KV cache**: bytes per token × context length (`--max-len`), where

```text
kv_bytes_per_token = 2 × layers × ceil(kv_heads / tp_size) × head_dim × element_bytes
```

| Value | From `config.json` |
| :--- | :--- |
| `layers` | `num_hidden_layers` |
| `kv_heads` | `num_key_value_heads` (handles GQA) |
| `head_dim` | `head_dim`, or `hidden_size / num_attention_heads` |
| `element_bytes` | 2 for 16-bit, 1 for an FP8 `--kv-cache-dtype` |

Models with multi-head latent attention (MLA), such as DeepSeek V2 and V3, store one compressed vector per token and layer, and every GPU keeps a full copy:

```text
kv_bytes_per_token = layers × (kv_lora_rank + qk_rope_head_dim) × element_bytes
```

## What is checked

On every selected GPU:

1. The weights fit in the memory that is free right now.
2. Weights plus KV cache fit in both the free memory and `total × --mem-util`.
3. At least 1 GiB of that budget is left for KV cache after the weights.
4. The full `total × --mem-util` reservation fits currently free memory, even if the smaller weights/KV estimate fits.
5. The `--mem-util` values of all containers on that GPU add up to no more than `1.0`.

Launches and restarts take a process-wide lock while they check and start, so two launches cannot both claim the same free memory.

## Best fit in the deployment dialog

Select a downloaded model, expand **Best fit**, choose a purpose, and calculate. The form changes only after **Apply settings**. Manual settings and command import are still available; there is no Best fit CLI command.

The assistant evaluates practical contexts from 2,048 through 262,144 tokens, plus the model's configured maximum when it is within the purpose ceiling and at least 2,048, and an exact Custom target. It maximizes a feasible tier up to the workload preference (Conversation 32,768; Coding 65,536; Long documents 131,072), then prefers fewer GPUs and lower reserved utilization at the same tier. These are soft ceilings, not universal minimums. An 8 GB GPU is not assigned a fixed context: model weights and KV bytes per token determine its capacity.

Automatic placement searches at most 64 prefixes across homogeneous GPU groups; it does not promise a global optimum across arbitrary mixed devices. Explicit GPU selection is respected. Per-GPU limits, attention-head constraints, compute capability, physical free memory, and existing managed reservations are considered separately. Unknown legacy GPU pinning is treated conservatively.

### Reserve policy (version 1)

- Weight estimate: active-snapshot loadable bytes × 1.08, divided over tensor-parallel GPUs.
- Runtime reserve per GPU: the larger of 1 GiB or 5% of total VRAM.
- Host/display headroom outside vLLM: the larger of 256 MiB or 3% of total VRAM.
- KV demand: tokens rounded up to a 16-token boundary, plus 10% allocator slack; retain at least a 1 GiB KV pool.
- Utilization: 0.05–0.90 in 0.01 increments, sufficient for the estimated workload and reserves. The whole reservation must fit physically and within uncommitted allocations.

These constants are conservative policy estimates, **not hardware-calibrated guarantees**. Small cards may legitimately receive no automatic proposal if safe reserves cannot fit.

### Workload and limitations

The default is one full-length request. Advanced input models `max(context, expected_requests × typical_total_tokens)`: one full-length request **or** the typical concurrent workload, not a full request in addition to all typical requests. Input includes prompts, history, tools, documents, and output. `max_num_seqs` must permit the stated concurrency, but does not reserve that many full-context sequences or guarantee throughput.

Only explicitly supported standard dense attention configurations are automatically sized. Unknown/MLA/hybrid/recurrent attention, active sliding windows, multimodal overhead, and unsupported quantization layouts return **Cannot estimate reliably**. An explicitly disabled sliding window is not treated as active. RoPE scaling and modern `rope_parameters` metadata do not change KV sizing; the configured maximum context is used without multiplying by a scaling factor. Explicit compute dtype overrides, pipeline/expert parallelism, CPU offload, speculative decoding, and extra flags stay manual; the assistant never erases them. Existing FP8 cache choices require compatible devices; it does not automatically change precision.

Results distinguish reduced context, model limits, no current fit, and uncertainty. A smaller context is not a claim that the workload is unusable. Suggestions change only GPU count/IDs, tensor parallelism, memory utilization, and context. Ports, keys, parsers, precision, networking, and security settings remain unchanged.

A proposal records calculation time but reserves nothing. Sizing-related edits invalidate it; launch/restart run checks again. Lower context alone does not necessarily reduce reserved VRAM: vLLM reserves according to memory utilization.

## Using several GPUs

<div className="diagram-container">
  <img src="/vllm-gpu-manager/img/diagrams/multi-gpu-placement.png" alt="Tensor and pipeline parallelism" />
  <div className="diagram-caption">Tensor parallelism splits each layer; pipeline parallelism splits the stack of layers.</div>
</div>

- **Tensor parallelism** (`--parallelism tensor`, default) splits every layer across the GPUs. It is fastest with NVLink or a fast PCIe link. The number of KV heads must divide evenly by the GPU count (MLA models such as DeepSeek are exempt).
- **Pipeline parallelism** (`--parallelism pipeline`) gives each GPU a block of layers. Use it without NVLink, or when the head count does not divide by the GPU count.

The manager reads `nvidia-smi topo -m` and shows how the GPUs are connected in the dashboard's deploy form.

### Pin exact GPUs

By default the first free GPUs are used. To choose:

```bash
vllm-manager model start Qwen/Qwen2.5-Coder-32B-Instruct --port 8080 --gpus 2 --gpu-ids 0,1
```

This becomes Docker's `--gpus '"device=0,1"'`.
