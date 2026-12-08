package api

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func testSizingModel() sizingModel {
	return sizingModel{Weights: 4 * bytesPerGiB, KV: modelKVCacheEstimate{Layers: 32, KeyValueHeads: 8, HeadDim: 128, DTypeBytes: 2, DefaultMaxModelLen: 262144, ModelType: "llama"}, AttentionHeads: 32}
}
func testFitRequest() BestFitRequest {
	return BestFitRequest{Model: "test/model", Purpose: "coding", GPUMode: "automatic", ConcurrentRequests: 1, Constraints: BestFitConstraints{DType: "auto", KVCacheDType: "auto", ParallelismMode: "tensor", MaxNumSeqs: 256}}
}
func testGPU(id int, gib uint64) GPUInfo {
	return GPUInfo{ID: id, Name: "test GPU", MemoryTotal: gib * bytesPerGiB, MemoryFree: gib * bytesPerGiB, ComputeCapability: "8.9"}
}

func TestBestFitSmallVRAMIsDynamic(t *testing.T) {
	req := testFitRequest()
	m := testSizingModel()
	r := planBestFit(req, m, []GPUInfo{testGPU(3, 8)}, nil)
	if r.Proposal == nil || r.Proposal.MaxLen != 8192 || r.Status != "limited_context" {
		t.Fatalf("8 GiB result: %+v", r)
	}
	if r.Proposal.GPUIDs[0] != 3 {
		t.Fatal("lost actual GPU ID")
	}
	m.Weights = bytesPerGiB
	smaller := planBestFit(req, m, []GPUInfo{testGPU(3, 8)}, nil)
	if smaller.Proposal == nil || smaller.Proposal.MaxLen <= r.Proposal.MaxLen {
		t.Fatalf("smaller model should get more context: %+v", smaller)
	}
	m = testSizingModel()
	m.KV.KeyValueHeads = 2
	efficient := planBestFit(req, m, []GPUInfo{testGPU(3, 8)}, nil)
	if efficient.Proposal == nil || efficient.Proposal.MaxLen <= r.Proposal.MaxLen {
		t.Fatalf("KV geometry must affect context: %+v", efficient)
	}
}
func TestBestFitTargetsPlacementAndConstraints(t *testing.T) {
	tests := []struct {
		name    string
		change  func(*BestFitRequest, *sizingModel, *[]GPUInfo)
		status  string
		context int
		count   int
	}{
		{"large hardware", func(_ *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) {}, "recommended", 65536, 1},
		{"exact custom", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) { r.Purpose = "custom"; r.TargetContext = 12345 }, "recommended", 12345, 1},
		{"custom fallback", func(r *BestFitRequest, _ *sizingModel, g *[]GPUInfo) {
			r.Purpose = "custom"
			r.TargetContext = 256000
			*g = []GPUInfo{testGPU(5, 8)}
		}, "requested_target_not_met", 8192, 1},
		{"model limit", func(_ *BestFitRequest, m *sizingModel, _ *[]GPUInfo) { m.KV.DefaultMaxModelLen = 16384 }, "limited_context", 16384, 1},
		{"weights cannot fit", func(_ *BestFitRequest, m *sizingModel, _ *[]GPUInfo) { m.Weights = 100 * bytesPerGiB }, "cannot_fit", 0, 0},
		{"explicit placement", func(r *BestFitRequest, _ *sizingModel, g *[]GPUInfo) {
			r.GPUMode = "selected"
			r.GPUIDs = []int{8}
			*g = append(*g, testGPU(8, 8))
		}, "limited_context", 8192, 1},
		{"missing placement", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) { r.GPUMode = "selected"; r.GPUIDs = []int{99} }, "cannot_fit", 0, 0},
		{"two GPUs improve tier", func(_ *BestFitRequest, _ *sizingModel, g *[]GPUInfo) { *g = []GPUInfo{testGPU(4, 8), testGPU(8, 8)} }, "limited_context", 32768, 2},
		{"pipeline not changed", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) { r.Constraints.ParallelismMode = "pipeline" }, "cannot_estimate", 0, 0},
		{"extra args not erased", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) { r.Constraints.HasExtraArgs = true }, "cannot_estimate", 0, 0},
		{"scheduler too small", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) {
			r.ConcurrentRequests = 4
			r.TypicalTokens = 1024
			r.Constraints.MaxNumSeqs = 1
		}, "cannot_fit", 0, 0},
		{"typical exceeds context", func(r *BestFitRequest, _ *sizingModel, _ *[]GPUInfo) { r.TypicalTokens = 100000 }, "cannot_fit", 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := testFitRequest()
			m := testSizingModel()
			g := []GPUInfo{testGPU(2, 24)}
			tt.change(&r, &m, &g)
			got := planBestFit(r, m, g, nil)
			if got.Status != tt.status {
				t.Fatalf("status=%s want %s: %+v", got.Status, tt.status, got)
			}
			if tt.count == 0 {
				if got.Proposal != nil {
					t.Fatal("unexpected applicable proposal")
				}
				return
			}
			if got.Proposal == nil || got.Proposal.MaxLen != tt.context || got.Proposal.GPUs != tt.count {
				t.Fatalf("proposal=%+v", got.Proposal)
			}
		})
	}
}
func TestBestFitAllocationsAndReservation(t *testing.T) {
	req := testFitRequest()
	m := testSizingModel()
	g := testGPU(7, 24)
	active := []ActiveModel{{State: "running", GPUIDs: "7", MemUtil: "0.8"}}
	r := planBestFit(req, m, []GPUInfo{g}, active)
	if r.Proposal != nil {
		t.Fatalf("committed allocations ignored: %+v", r)
	}
	g.MemoryFree = 5 * bytesPerGiB
	r = planBestFit(req, m, []GPUInfo{g}, nil)
	if r.Proposal != nil {
		t.Fatal("physical availability ignored")
	}
	// Context may fit inside a requested KV budget, but startup reserves the full
	// utilization fraction. Never promise a reservation bigger than free VRAM.
	_, err := evaluateBestFitPlacement(m, []GPUInfo{g}, 2048, .9)
	if err == nil || !strings.Contains(err.Error(), "reserve") {
		t.Fatalf("reservation check: %v", err)
	}
	r = planBestFit(req, m, []GPUInfo{testGPU(7, 24)}, []ActiveModel{{State: "paused", GPUIDs: "all", MemUtil: "1"}})
	if r.Proposal != nil {
		t.Fatal("paused/all allocations ignored")
	}
}
func TestBestFitConcurrencyAndDeterminism(t *testing.T) {
	req := testFitRequest()
	req.ConcurrentRequests = 4
	req.TypicalTokens = 32768
	g := []GPUInfo{testGPU(9, 24), testGPU(2, 24)}
	a := planBestFit(req, testSizingModel(), g, nil)
	b := planBestFit(req, testSizingModel(), []GPUInfo{g[1], g[0]}, nil)
	if a.Proposal == nil || a.Proposal.GPUs != 2 || a.Assumptions.LiveTokens != 131072 {
		t.Fatalf("concurrent sizing: %+v", a)
	}
	x, _ := json.Marshal(a.Proposal)
	y, _ := json.Marshal(b.Proposal)
	if string(x) != string(y) {
		t.Fatalf("nondeterministic proposals %s %s", x, y)
	}
}
func TestBestFitValidation(t *testing.T) {
	for _, change := range []func(*BestFitRequest){
		func(r *BestFitRequest) { r.Model = "../secret" }, func(r *BestFitRequest) { r.Purpose = "unknown" },
		func(r *BestFitRequest) { r.Purpose = "custom" }, func(r *BestFitRequest) { r.GPUMode = "selected" },
		func(r *BestFitRequest) { r.ConcurrentRequests = 257 }, func(r *BestFitRequest) { r.ConcurrentRequests = 2 },
		func(r *BestFitRequest) { r.GPUMode = "selected"; r.GPUIDs = []int{2, 2} }, func(r *BestFitRequest) { r.TargetContext = bestFitMaxContext + 1 },
		func(r *BestFitRequest) { r.Constraints.CPUOffloadGB = "NaN" },
	} {
		r := testFitRequest()
		change(&r)
		if err := r.validate(); err == nil {
			t.Fatalf("invalid request accepted: %+v", r)
		}
	}
}
func TestBestFitFP8ChecksEveryDevice(t *testing.T) {
	r := testFitRequest()
	r.Constraints.KVCacheDType = "fp8"
	r.GPUMode = "selected"
	r.GPUIDs = []int{1, 2}
	g := []GPUInfo{testGPU(1, 24), testGPU(2, 24)}
	g[1].ComputeCapability = "8.6"
	got := planBestFit(r, testSizingModel(), g, nil)
	if got.Proposal != nil {
		t.Fatal("accepted unsupported FP8 device")
	}
}
func TestBestFitBoundedPlacements(t *testing.T) {
	r := testFitRequest()
	g := []GPUInfo{}
	for i := 0; i < 64; i++ {
		g = append(g, testGPU(i, 24))
	}
	if n := len(bestFitPlacements(r, g, nil)); n != 64 {
		t.Fatalf("want 64 prefixes, got %d", n)
	}
	g = append(g, testGPU(64, 24))
	if got := planBestFit(r, testSizingModel(), g, nil); got.Status != "cannot_estimate" {
		t.Fatal("unbounded host accepted")
	}
}

func TestActiveSnapshotWeightSize(t *testing.T) {
	cache := t.TempDir()
	model := "test/model"
	writeVRAMTestModel(t, cache, model, tinyVRAMConfig(4096), 32)
	root := modelCacheDir(cache, model)
	dir := filepath.Join(root, "snapshots", "test-revision")
	blobs := filepath.Join(root, "blobs")
	os.MkdirAll(blobs, 0700)
	if err := os.WriteFile(filepath.Join(blobs, "weight"), make([]byte, 123), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(blobs, "weight"), filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "pytorch_model.bin"), make([]byte, 999), 0600)
	os.MkdirAll(filepath.Join(root, "snapshots", "old"), 0700)
	os.WriteFile(filepath.Join(root, "snapshots", "old", "model.safetensors"), make([]byte, 2000), 0600)
	path, err := activeSizingConfig(cache, model)
	if err != nil {
		t.Fatal(err)
	}
	bytes, err := activeWeightBytes(path)
	if err != nil || bytes != 123 {
		t.Fatalf("active format/revision/symlink size=%d err=%v", bytes, err)
	}
	os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(`{"weight_map":{"a":"missing.safetensors"}}`), 0600)
	if _, err := activeWeightBytes(path); err == nil {
		t.Fatal("missing index shard accepted")
	}
	os.WriteFile(filepath.Join(root, "refs", "main"), []byte("incomplete"), 0600)
	if _, err := activeSizingConfig(cache, model); err == nil {
		t.Fatal("broken active ref silently fell back")
	}
}
func TestIncompleteWeightShards(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "config.json")
	os.WriteFile(p, []byte(`{}`), 0600)
	os.WriteFile(filepath.Join(dir, "model-00001-of-00002.safetensors"), []byte("weights"), 0600)
	if _, err := activeWeightBytes(p); err == nil {
		t.Fatal("incomplete shard set accepted")
	}
	os.WriteFile(filepath.Join(dir, "model-00002-of-00002.safetensors"), []byte("weights"), 0600)
	if n, err := activeWeightBytes(p); err != nil || n != 14 {
		t.Fatalf("complete shards %d %v", n, err)
	}
}
func TestModelSizingSupportAndOverflow(t *testing.T) {
	for _, extra := range []string{`"model_type":"deepseek_v4"`, `"model_type":"llama","sliding_window":4096`, `"model_type":"llama","vision_config":{}`} {
		cache := t.TempDir()
		config := strings.TrimSuffix(tinyVRAMConfig(8192), "}") + "," + extra + "}"
		writeVRAMTestModel(t, cache, "test/model", config, 32)
		if _, err := loadSizingModel(cache, "test/model"); err == nil {
			t.Fatalf("unsupported metadata accepted: %s", extra)
		}
	}
	if _, err := modelMemoryRequirement(^uint64(0), testSizingModel().KV, 1, 8192, 0); err == nil {
		t.Fatal("overflow accepted")
	}
	if _, err := parseGPUMemoryUtilization("NaN"); err == nil {
		t.Fatal("NaN utilization accepted")
	}
}

func TestSizingSupportedDenseMetadata(t *testing.T) {
	cache := t.TempDir()
	config := strings.TrimSuffix(tinyVRAMConfig(8192), "}") + `,"model_type":"qwen2","sliding_window":32768,"use_sliding_window":false}`
	writeVRAMTestModel(t, cache, "test/model", config, 32)
	p, err := activeSizingConfig(cache, "test/model")
	if err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(filepath.Dir(p), "model.safetensors"), make([]byte, 100), 0600)
	m, err := loadSizingModel(cache, "test/model")
	if err != nil || m.Weights != 100 {
		t.Fatalf("inactive window should use dense sizing: %+v %v", m, err)
	}
}
func TestBF16ChecksEveryDevice(t *testing.T) {
	r := testFitRequest()
	m := testSizingModel()
	m.ComputeDType = "bfloat16"
	g := testGPU(1, 24)
	g.ComputeCapability = "7.5"
	got := planBestFit(r, m, []GPUInfo{g}, nil)
	if got.Proposal != nil || !strings.Contains(strings.Join(got.Reasons, " "), "bfloat16") {
		t.Fatalf("BF16 compatibility not checked: %+v", got)
	}
}
func TestBestFitHostSnapshotAndFailures(t *testing.T) {
	cache := t.TempDir()
	config := strings.TrimSuffix(tinyVRAMConfig(32768), "}") + `,"model_type":"llama"}`
	writeVRAMTestModel(t, cache, "test/model", config, 32)
	p, _ := activeSizingConfig(cache, "test/model")
	os.WriteFile(filepath.Join(filepath.Dir(p), "model.safetensors"), make([]byte, 100), 0600)
	oldGPU, oldSnapshot := getGPUInfo, snapshotManagedContainersFn
	t.Cleanup(func() { getGPUInfo = oldGPU; snapshotManagedContainersFn = oldSnapshot })
	gpuCalls, snapshotCalls := 0, 0
	getGPUInfo = func() ([]GPUInfo, error) { gpuCalls++; return []GPUInfo{testGPU(3, 8)}, nil }
	snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) { snapshotCalls++; return nil, nil }
	got, err := CalculateBestFit(cache, testFitRequest())
	if err != nil || got.Proposal == nil || gpuCalls != 1 || snapshotCalls != 1 {
		t.Fatalf("read-only snapshot: %+v %v, calls %d %d", got, err, gpuCalls, snapshotCalls)
	}
	snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) { return nil, fmt.Errorf("daemon unavailable") }
	if _, err := CalculateBestFit(cache, testFitRequest()); err == nil || IsValidationError(err) {
		t.Fatal("Docker failure must be an operational error")
	}
	getGPUInfo = func() ([]GPUInfo, error) { return nil, fmt.Errorf("nvidia-smi unavailable") }
	if _, err := CalculateBestFit(cache, testFitRequest()); err == nil {
		t.Fatal("GPU failure must not appear as a successful estimate")
	}
}
func TestPreflightRechecksFullReservation(t *testing.T) {
	cache := t.TempDir()
	writeVRAMTestModel(t, cache, "test/model", tinyVRAMConfig(8192), 32)
	g := testGPU(0, 8)
	g.MemoryFree = 4 * bytesPerGiB
	err := CheckModelFitsInVRAM("test/model", cache, []GPUInfo{g}, 1, "tensor", "0.9", "2048", "auto", 0)
	if err == nil || !strings.Contains(err.Error(), "requested utilization reserves") {
		t.Fatalf("stale reservation should be rejected: %v", err)
	}
}

func TestWeightInputsRejectEmptyAndEscapingIndex(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "config.json")
	os.WriteFile(p, []byte(`{}`), 0600)
	if _, err := activeWeightBytes(p); err == nil {
		t.Fatal("missing weights accepted")
	}
	os.WriteFile(filepath.Join(dir, "model.safetensors"), nil, 0600)
	if _, err := activeWeightBytes(p); err == nil {
		t.Fatal("empty weights accepted")
	}
	os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(`{"weight_map":{"a":"../secret.safetensors"}}`), 0600)
	if _, err := activeWeightBytes(p); err == nil {
		t.Fatal("escaping index accepted")
	}
}
func TestKVOverflowAndMissingCapability(t *testing.T) {
	kv := testSizingModel().KV
	kv.Layers = int(^uint(0) >> 1)
	kv.HeadDim = int(^uint(0) >> 1)
	if _, err := modelMemoryRequirement(1, kv, 1, 262144, 0); err == nil {
		t.Fatal("KV geometry overflow accepted")
	}
	g := testGPU(0, 24)
	g.ComputeCapability = ""
	got := planBestFit(testFitRequest(), testSizingModel(), []GPUInfo{g}, nil)
	if got.Proposal != nil {
		t.Fatal("missing compute capability accepted")
	}
}

func TestSizingRoPEMetadataDoesNotChangeKVGeometry(t *testing.T) {
	cases := []struct {
		name, modelType, dtypeKey, ropeKey, ropeJSON string
		limit                                        int
	}{
		{"llama-3.1", "llama", "torch_dtype", "rope_scaling", `{"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192}`, 131072},
		{"llama-3.2", "llama", "torch_dtype", "rope_scaling", `{"rope_type":"llama3","factor":32,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192}`, 131072},
		{"llama-3.3", "llama", "torch_dtype", "rope_scaling", `{"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192}`, 131072},
		{"recent-transformers-default", "qwen3", "dtype", "rope_parameters", `{"rope_type":"default","rope_theta":1000000}`, 40960},
		{"recent-transformers-scaled", "llama", "dtype", "rope_parameters", `{"rope_type":"llama3","rope_theta":500000,"factor":8,"original_max_position_embeddings":8192}`, 131072},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			var config map[string]interface{}
			if err := json.Unmarshal([]byte(tinyVRAMConfig(tt.limit)), &config); err != nil {
				t.Fatal(err)
			}
			delete(config, "torch_dtype")
			config[tt.dtypeKey] = "bfloat16"
			config["model_type"] = tt.modelType
			var rope interface{}
			if err := json.Unmarshal([]byte(tt.ropeJSON), &rope); err != nil {
				t.Fatal(err)
			}
			baselineJSON, err := json.Marshal(config)
			if err != nil {
				t.Fatal(err)
			}
			baseline, err := readModelKVCacheEstimate(baselineJSON)
			if err != nil {
				t.Fatal(err)
			}
			config[tt.ropeKey] = rope
			data, err := json.Marshal(config)
			if err != nil {
				t.Fatal(err)
			}
			cache := t.TempDir()
			writeVRAMTestModel(t, cache, "test/model", string(data), 32)
			p, err := activeSizingConfig(cache, "test/model")
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(filepath.Dir(p), "model.safetensors"), make([]byte, 100), 0600); err != nil {
				t.Fatal(err)
			}
			model, err := loadSizingModel(cache, "test/model")
			if err != nil {
				t.Fatalf("RoPE metadata should not disable sizing: %v", err)
			}
			if model.KV.fullBytesPerToken() != baseline.fullBytesPerToken() {
				t.Fatal("RoPE metadata changed KV bytes per token")
			}
			if model.KV.DefaultMaxModelLen != tt.limit {
				t.Fatalf("must retain configured context, not multiply it by the RoPE factor: %+v", model.KV)
			}
			req := testFitRequest()
			req.Purpose = "custom"
			req.TargetContext = tt.limit
			got := planBestFit(req, model, []GPUInfo{testGPU(0, 24)}, nil)
			if got.Proposal == nil || got.Proposal.MaxLen != tt.limit {
				t.Fatalf("expected proposal within the configured context: %+v", got)
			}
		})
	}
}

func TestBestFitIncludesModelMaximum(t *testing.T) {
	for _, tt := range []struct {
		name, purpose string
		gib           uint64
		want          int
	}{
		{"non-tier maximum fits", "coding", 24, 40960},
		{"non-tier maximum exceeds memory", "coding", 12, 32768},
		{"purpose ceiling remains respected", "conversation", 24, 32768},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := testFitRequest()
			req.Purpose = tt.purpose
			model := testSizingModel()
			model.KV.ModelType = "qwen3"
			model.KV.DefaultMaxModelLen = 40960
			got := planBestFit(req, model, []GPUInfo{testGPU(0, tt.gib)}, nil)
			if got.Proposal == nil || got.Proposal.MaxLen != tt.want {
				t.Fatalf("context=%+v want %d", got.Proposal, tt.want)
			}
		})
	}
	req := testFitRequest()
	model := testSizingModel()
	model.KV.DefaultMaxModelLen = 1024
	if got := planBestFit(req, model, []GPUInfo{testGPU(0, 24)}, nil); got.Proposal != nil {
		t.Fatal("a model limit below the automatic practical floor must remain manual")
	}
}

func TestBestFitNormalizesCPUOffloadLikeLaunch(t *testing.T) {
	for _, raw := range []string{"4 ", " 4", "\t4\n", " 0 ", " 00 ", " ", ""} {
		t.Run(fmt.Sprintf("%q", raw), func(t *testing.T) {
			expected, err := normalizeCPUOffloadGB(raw)
			if err != nil {
				t.Fatal(err)
			}
			req := testFitRequest()
			req.Constraints.CPUOffloadGB = raw
			if err := req.validate(); err != nil {
				t.Fatalf("launch accepts this offload value: %v", err)
			}
			if req.Constraints.CPUOffloadGB != strconv.Itoa(expected) {
				t.Fatalf("offload not canonicalized: %q", req.Constraints.CPUOffloadGB)
			}
			reason := unsupportedBestFitConstraints(req.Constraints)
			if expected == 0 && reason != "" {
				t.Fatalf("zero offload should not prevent sizing: %s", reason)
			}
			if expected > 0 && !strings.Contains(reason, "CPU offload requires manual sizing") {
				t.Fatalf("positive offload should retain its explicit manual-sizing outcome: %s", reason)
			}
		})
	}
	for _, raw := range []string{"4.5 ", "-1 ", "bad ", "1048577 "} {
		req := testFitRequest()
		req.Constraints.CPUOffloadGB = raw
		if err := req.validate(); err == nil {
			t.Fatalf("invalid/unbounded offload accepted: %q", raw)
		}
	}
}

func TestBestFitDistinguishesServersFromDownloads(t *testing.T) {
	cache := t.TempDir()
	config := strings.TrimSuffix(tinyVRAMConfig(32768), "}") + `,"model_type":"qwen2"}`
	writeVRAMTestModel(t, cache, "test/model", config, 32)
	p, err := activeSizingConfig(cache, "test/model")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(filepath.Dir(p), "model.safetensors"), make([]byte, 100), 0600); err != nil {
		t.Fatal(err)
	}
	oldGPU, oldSnapshot := getGPUInfo, snapshotManagedContainersFn
	t.Cleanup(func() { getGPUInfo = oldGPU; snapshotManagedContainersFn = oldSnapshot })
	getGPUInfo = func() ([]GPUInfo, error) { return []GPUInfo{testGPU(0, 8)}, nil }
	for _, tt := range []struct {
		name, containerName, kind, state, model string
		blocked                                 bool
	}{
		{"running server", "vllm-model-9000", containerKindServer, "running", "test/model", false},
		{"restarting server", "vllm-model-9000", containerKindServer, "restarting", "test/model", false},
		{"running download", "vllm-download-model", containerKindDownload, "running", "test/model", true},
		{"created download", "vllm-download-model", containerKindDownload, "created", "test/model", true},
		{"completed download", "vllm-download-model", containerKindDownload, "exited", "test/model", false},
		{"different model downloading", "vllm-download-other", containerKindDownload, "running", "test/other", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			labels := map[string]string{managedContainerLabel: "true", containerKindLabel: tt.kind, containerModelLabel: tt.model, containerLaunchSpecVersionLabel: LaunchSpecVersion, containerLaunchSpecLabel: `{"model":"test/model","gpus":1,"gpu_ids":"0","mem_util":"0.5"}`}
			snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) {
				return []managedVLLMContainer{{name: tt.containerName, state: tt.state, labels: labels}}, nil
			}
			got, err := CalculateBestFit(cache, testFitRequest())
			if err != nil {
				t.Fatal(err)
			}
			if tt.blocked {
				if got.Status != "cannot_estimate" || got.Proposal != nil || !strings.Contains(strings.Join(got.Reasons, " "), "still downloading") {
					t.Fatalf("expected download block: %+v", got)
				}
			} else if got.Proposal == nil {
				t.Fatalf("server/finished/unrelated download must not block sizing: %+v", got)
			}
		})
	}
}
