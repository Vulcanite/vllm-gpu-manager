package api

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// ModelMemoryRequirement is shared by launch preflight and Best fit. Runtime
// reserves are policy layered on top, not a second weights/KV calculation.
type ModelMemoryRequirement struct {
	WeightsBytes    uint64 `json:"weights_bytes"`
	KVBytes         uint64 `json:"kv_bytes"`
	KVBytesPerToken uint64 `json:"kv_bytes_per_token"`
}

func modelMemoryRequirement(weights uint64, kv modelKVCacheEstimate, gpuCount, tokens, offloadGB int) (ModelMemoryRequirement, error) {
	var r ModelMemoryRequirement
	if gpuCount < 1 || tokens < 0 || offloadGB < 0 {
		return r, validationError("invalid memory calculation inputs")
	}
	w := float64(weights) / float64(gpuCount) * modelVRAMSafetyMargin
	if w >= float64(^uint64(0)) {
		return r, validationError("model weights estimate overflows uint64")
	}
	r.WeightsBytes = uint64(math.Ceil(w))
	offload, ok := checkedMulUint64(uint64(offloadGB), bytesPerGiB)
	if !ok {
		return r, validationError("CPU offload estimate overflows uint64")
	}
	if offload >= r.WeightsBytes {
		r.WeightsBytes = 0
	} else {
		r.WeightsBytes -= offload
	}
	var err error
	if kv.isComplete() {
		r.KVBytesPerToken, err = kv.bytesPerTokenPerGPU(gpuCount)
		if err != nil {
			return r, err
		}
		r.KVBytes, ok = checkedMulUint64(r.KVBytesPerToken, uint64(tokens))
		if !ok {
			return r, validationError("KV cache size estimate overflows uint64; reduce max_model_len")
		}
	}
	if r.WeightsBytes > ^uint64(0)-r.KVBytes {
		return r, validationError("combined model weights plus KV cache estimate overflows uint64")
	}
	return r, nil
}

type sizingModel struct {
	Weights        uint64
	KV             modelKVCacheEstimate
	AttentionHeads int
	Quantization   string
	ComputeDType   string
}

// Read the same active snapshot for config and weights. A broken refs/main must
// not fall back to a different, possibly stale revision for an automatic proposal.
func activeSizingConfig(hfCache, model string) (string, error) {
	root := modelCacheDir(hfCache, model)
	ref, err := os.ReadFile(filepath.Join(root, "refs", "main"))
	if err == nil {
		revision := strings.TrimSpace(string(ref))
		if revision == "" || filepath.Base(revision) != revision || revision == "." || strings.Contains(revision, "..") {
			return "", fmt.Errorf("invalid active snapshot reference")
		}
		p := filepath.Join(root, "snapshots", revision, "config.json")
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("active snapshot config is missing")
		}
		return p, nil
	}
	if !os.IsNotExist(err) {
		return "", err
	}
	return findModelConfigPath(hfCache, model)
}

var shardFilePattern = regexp.MustCompile(`^(model|pytorch_model)-(\d{5})-of-(\d{5})\.(safetensors|bin)$`)

// activeWeightBytes follows HF symlinks but counts only files used by one active
// weight format. An index is authoritative: every referenced shard must exist.
func activeWeightBytes(configPath string) (uint64, error) {
	dir := filepath.Dir(configPath)
	files := []string{}
	for _, indexName := range []string{"model.safetensors.index.json", "pytorch_model.bin.index.json"} {
		data, err := os.ReadFile(filepath.Join(dir, indexName))
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return 0, err
		}
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err = json.Unmarshal(data, &index); err != nil || len(index.WeightMap) == 0 {
			return 0, fmt.Errorf("invalid weight index")
		}
		unique := map[string]bool{}
		for _, name := range index.WeightMap {
			ext := ".bin"
			if strings.Contains(indexName, "safetensors") {
				ext = ".safetensors"
			}
			if name == "" || filepath.Base(name) != name || !strings.HasSuffix(name, ext) {
				return 0, fmt.Errorf("unsupported weight index path")
			}
			unique[name] = true
		}
		for name := range unique {
			files = append(files, name)
		}
		break
	}
	if len(files) == 0 {
		// Standard single-file and complete numbered shards only; auxiliary weights
		// and adapters cannot safely stand in for a complete base model.
		for _, name := range []string{"model.safetensors", "pytorch_model.bin"} {
			if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
				files = []string{name}
				break
			} else if !os.IsNotExist(err) {
				return 0, err
			}
		}
	}
	if len(files) == 0 {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return 0, err
		}
		for _, ext := range []string{"safetensors", "bin"} {
			var matches []string
			total := ""
			for _, entry := range entries {
				m := shardFilePattern.FindStringSubmatch(entry.Name())
				if len(m) == 0 || m[4] != ext {
					continue
				}
				if total != "" && total != m[3] {
					return 0, fmt.Errorf("ambiguous weight shards")
				}
				total = m[3]
				matches = append(matches, entry.Name())
			}
			if len(matches) > 0 {
				sort.Strings(matches)
				for i, name := range matches {
					m := shardFilePattern.FindStringSubmatch(name)
					if m[2] != fmt.Sprintf("%05d", i+1) || m[3] != fmt.Sprintf("%05d", len(matches)) {
						return 0, fmt.Errorf("incomplete weight shards")
					}
				}
				files = matches
				break
			}
		}
	}
	if len(files) == 0 {
		return 0, fmt.Errorf("no complete supported weights in active snapshot")
	}
	var bytes uint64
	for _, name := range files {
		stat, err := os.Stat(filepath.Join(dir, name))
		if err != nil || !stat.Mode().IsRegular() || stat.Size() <= 0 {
			return 0, fmt.Errorf("missing or empty weight shard %s", name)
		}
		if uint64(stat.Size()) > ^uint64(0)-bytes {
			return 0, fmt.Errorf("weight size overflows uint64")
		}
		bytes += uint64(stat.Size())
	}
	return bytes, nil
}

func loadSizingModel(hfCache, model string) (sizingModel, error) {
	var m sizingModel
	p, err := activeSizingConfig(hfCache, model)
	if err != nil {
		return m, err
	}
	data, err := os.ReadFile(p)
	if err != nil {
		return m, err
	}
	var root map[string]interface{}
	if err = json.Unmarshal(data, &root); err != nil {
		return m, err
	}
	// Config reader uses this exact path too when refs/main exists; do not mix
	// revisions if a concurrent download changes refs during this read.
	m.KV, err = readModelKVCacheEstimate(data)
	if err != nil {
		return m, err
	}
	if m.KV.IsMultimodal {
		return m, fmt.Errorf("multimodal runtime memory cannot be estimated reliably; use manual deployment")
	}
	switch m.KV.ModelType {
	case "llama", "qwen2", "qwen3", "mistral", "gpt_neox", "opt", "bloom":
	default:
		return m, fmt.Errorf("automatic KV sizing is not supported for model type %q; use manual deployment", m.KV.ModelType)
	}
	// Qwen configs may carry an inactive sliding_window. Only explicit false
	// disables it; missing flags on Mistral-like configs are not assumed false.
	if window, ok := root["sliding_window"]; ok && window != nil && window != float64(0) {
		enabled, explicit := root["use_sliding_window"].(bool)
		if !explicit || enabled {
			return m, fmt.Errorf("sliding-window attention requires manual sizing")
		}
	}
	if layers, ok := root["layer_types"].([]interface{}); ok {
		for _, layer := range layers {
			if layer != "full_attention" {
				return m, fmt.Errorf("hybrid attention requires manual sizing")
			}
		}
	}
	for _, key := range []string{"kv_lora_rank", "mamba_d_state", "ssm_cfg", "attention_chunk_size", "hybrid_layer_pattern"} {
		if v, ok := root[key]; ok && v != nil && v != float64(0) && v != "" {
			return m, fmt.Errorf("%s attention metadata requires architecture-specific sizing; use manual deployment", key)
		}
	}
	// rope_scaling and newer Transformers' rope_parameters describe positional
	// encoding, not KV-cache geometry. Their presence must not disable sizing.
	// Keep the configured maximum context; do not multiply it by a RoPE factor.
	if _, ok := root["adapter_config"]; ok {
		return m, fmt.Errorf("adapter memory is not supported by automatic sizing")
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(p), "adapter_config.json")); err == nil {
		return m, fmt.Errorf("adapter-only snapshots are not supported by automatic sizing")
	}
	if m.KV.DefaultMaxModelLen <= 0 {
		return m, fmt.Errorf("supported maximum context is missing")
	}
	m.AttentionHeads, _ = getConfigInt(root, root, "num_attention_heads", "n_head", "num_heads")
	if m.AttentionHeads <= 0 || m.KV.KeyValueHeads > m.AttentionHeads || m.AttentionHeads%m.KV.KeyValueHeads != 0 {
		return m, fmt.Errorf("invalid attention/KV head geometry")
	}
	m.ComputeDType, _ = getConfigString(root, nil, "torch_dtype", "dtype")
	if m.KV.DTypeBytes != 2 {
		return m, fmt.Errorf("automatic sizing requires a float16/bfloat16 model compute dtype")
	}
	m.Weights, err = activeWeightBytes(p)
	if err != nil {
		return m, err
	}
	if q, ok := getConfigObject(root, "quantization_config"); ok {
		method, _ := getConfigString(q, nil, "quant_method")
		switch strings.ToLower(method) {
		case "awq", "gptq", "fp8", "compressed-tensors":
			m.Quantization = strings.ToLower(method)
		default:
			return m, fmt.Errorf("quantization format %q requires manual memory sizing", method)
		}
		// Compressed tensor formats have varying compatibility and runtime expansion.
		if m.Quantization == "compressed-tensors" {
			return m, fmt.Errorf("compressed-tensors runtime layout requires manual memory sizing")
		}
	}
	return m, nil
}
