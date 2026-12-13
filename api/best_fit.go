package api

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"
)

const bestFitPolicyVersion = "1"
const bestFitMaxContext = 16 * 1024 * 1024

// These ceilings are workload preferences, never minimum model requirements.
type BestFitProfile struct {
	Purpose          string `json:"purpose"`
	Label            string `json:"label"`
	PreferredContext int    `json:"preferred_context"`
}

func BestFitProfiles() []BestFitProfile {
	return []BestFitProfile{
		{"conversation", "Conversation", 32768}, {"coding", "Coding", 65536}, {"documents", "Long documents", 131072}, {"custom", "Custom", 0},
	}
}

type BestFitConstraints struct {
	DType             string `json:"dtype"`
	KVCacheDType      string `json:"kv_cache_dtype"`
	ParallelismMode   string `json:"parallelism_mode"`
	CPUOffloadGB      string `json:"cpu_offload_gb"`
	MaxNumSeqs        int    `json:"max_num_seqs"`
	HasExtraArgs      bool   `json:"has_extra_args"`
	Speculative       bool   `json:"speculative"`
	ExpertParallel    bool   `json:"expert_parallel"`
	LanguageModelOnly bool   `json:"language_model_only"`
}
type BestFitRequest struct {
	Model              string             `json:"model"`
	Purpose            string             `json:"purpose"`
	TargetContext      int                `json:"target_context"`
	GPUMode            string             `json:"gpu_mode"`
	GPUIDs             []int              `json:"gpu_ids"`
	ConcurrentRequests int                `json:"concurrent_requests"`
	TypicalTokens      int                `json:"typical_tokens"`
	Constraints        BestFitConstraints `json:"constraints"`
}

type BestFitProposal struct {
	GPUs            int    `json:"gpus"`
	GPUIDs          []int  `json:"gpu_ids"`
	ParallelismMode string `json:"parallelism_mode"`
	MemUtil         string `json:"mem_util"`
	MaxLen          int    `json:"max_len"`
}
type BestFitTargets struct {
	PreferredContext  int    `json:"preferred_context"`
	ProposedContext   int    `json:"proposed_context"`
	ModelContextLimit int    `json:"model_context_limit"`
	ContextOutcome    string `json:"context_outcome"`
	WorkloadOutcome   string `json:"workload_outcome"`
}
type BestFitAssumptions struct {
	PolicyVersion      string `json:"policy_version"`
	ConcurrentRequests int    `json:"concurrent_requests"`
	TypicalTokens      int    `json:"typical_tokens"`
	LiveTokens         int    `json:"live_tokens"`
	Description        string `json:"description"`
}
type BestFitGPUResource struct {
	GPUID               int    `json:"gpu_id"`
	TotalBytes          uint64 `json:"total_bytes"`
	FreeBytes           uint64 `json:"free_bytes"`
	BudgetBytes         uint64 `json:"budget_bytes"`
	WeightsBytes        uint64 `json:"weights_bytes"`
	KVBytes             uint64 `json:"kv_bytes"`
	RuntimeReserveBytes uint64 `json:"runtime_reserve_bytes"`
	HeadroomBytes       uint64 `json:"headroom_bytes"`
	HostReserveBytes    uint64 `json:"host_reserve_bytes"`
}
type BestFitResponse struct {
	Status           string               `json:"status"`
	Proposal         *BestFitProposal     `json:"proposal"`
	Targets          BestFitTargets       `json:"targets"`
	Assumptions      BestFitAssumptions   `json:"assumptions"`
	Resources        []BestFitGPUResource `json:"resources"`
	Reasons          []string             `json:"reasons"`
	Warnings         []string             `json:"warnings"`
	Confidence       string               `json:"confidence"`
	CalculatedAt     time.Time            `json:"calculated_at"`
	InputFingerprint string               `json:"input_fingerprint"`
}

func (r *BestFitRequest) validate() error {
	r.Model = strings.TrimSpace(r.Model)
	if err := ValidateModelID(r.Model); err != nil {
		return err
	}
	found := false
	for _, p := range BestFitProfiles() {
		if p.Purpose == r.Purpose {
			found = true
		}
	}
	if !found {
		return validationError("unknown Best fit purpose")
	}
	if r.TargetContext < 0 || r.TargetContext > bestFitMaxContext || (r.Purpose == "custom" && r.TargetContext == 0) || (r.Purpose != "custom" && r.TargetContext != 0) {
		return validationError("Custom context must be between 1 and %d; other purposes use their preferred context", bestFitMaxContext)
	}
	if r.GPUMode != "automatic" && r.GPUMode != "selected" {
		return validationError("gpu_mode must be automatic or selected")
	}
	if len(r.GPUIDs) > 64 || (r.GPUMode == "selected" && len(r.GPUIDs) == 0) || (r.GPUMode == "automatic" && len(r.GPUIDs) != 0) {
		return validationError("selected GPU mode requires 1–64 explicit GPU IDs; automatic mode requires none")
	}
	seen := map[int]bool{}
	for _, id := range r.GPUIDs {
		if id < 0 || seen[id] {
			return validationError("GPU IDs must be distinct non-negative integers")
		}
		seen[id] = true
	}
	if r.ConcurrentRequests == 0 {
		r.ConcurrentRequests = 1
	}
	if r.ConcurrentRequests < 1 || r.ConcurrentRequests > 256 || r.TypicalTokens < 0 || r.TypicalTokens > bestFitMaxContext || (r.ConcurrentRequests > 1 && r.TypicalTokens == 0) {
		return validationError("expected requests must be 1–256; concurrent workloads require a positive typical token count")
	}
	if r.Constraints.MaxNumSeqs < 0 || r.Constraints.MaxNumSeqs > 1048576 {
		return validationError("invalid scheduler sequence limit")
	}
	if r.Constraints.DType != "" && r.Constraints.DType != "auto" && r.Constraints.DType != "float16" && r.Constraints.DType != "bfloat16" && r.Constraints.DType != "float32" {
		return validationError("invalid dtype constraint")
	}
	if _, err := normalizeKVCacheDType(r.Constraints.KVCacheDType); err != nil {
		return err
	}
	if r.Constraints.ParallelismMode != "" && r.Constraints.ParallelismMode != "tensor" && r.Constraints.ParallelismMode != "pipeline" {
		return validationError("invalid parallelism constraint")
	}
	// Match launch normalization, including whitespace and empty/zero values.
	cpuOffloadGB, err := normalizeCPUOffloadGB(r.Constraints.CPUOffloadGB)
	if err != nil || cpuOffloadGB > maxCPUOffloadGB {
		return validationError("invalid CPU offload constraint")
	}
	r.Constraints.CPUOffloadGB = strconv.Itoa(cpuOffloadGB)

	sort.Ints(r.GPUIDs)
	return nil
}

func bestFitBase(r BestFitRequest) BestFitResponse {
	data, _ := json.Marshal(r)
	hash := sha256.Sum256(data)
	target := r.TargetContext
	for _, p := range BestFitProfiles() {
		if p.Purpose == r.Purpose && target == 0 {
			target = p.PreferredContext
		}
	}
	return BestFitResponse{
		Status: "cannot_estimate", Confidence: "unavailable", CalculatedAt: time.Now().UTC(), InputFingerprint: hex.EncodeToString(hash[:]),
		Targets:     BestFitTargets{PreferredContext: target, ContextOutcome: "not_met", WorkloadOutcome: "not_assessed"},
		Assumptions: BestFitAssumptions{PolicyVersion: bestFitPolicyVersion, ConcurrentRequests: r.ConcurrentRequests, TypicalTokens: r.TypicalTokens, Description: "One full-length request OR the stated typical concurrent workload; not all requests at full context. Memory estimates are not throughput guarantees."},
		Reasons:     []string{}, Warnings: []string{"This is an estimate, not a GPU reservation. Deployment rechecks current resources.", "Lowering context alone does not lower vLLM's memory reservation; memory utilization is proposed together with context."}, Resources: []BestFitGPUResource{},
	}
}

// CalculateBestFit collects read-only host state once; it never calls readiness
// probes, downloads, inference servers, or container lifecycle operations.
func CalculateBestFit(hfCache string, req BestFitRequest) (BestFitResponse, error) {
	if err := req.validate(); err != nil {
		return BestFitResponse{}, err
	}
	result := bestFitBase(req)
	m, err := loadSizingModel(hfCache, req.Model)
	if err != nil {
		result.Reasons = []string{err.Error()}
		return result, nil
	}
	if why := unsupportedBestFitConstraints(req.Constraints); why != "" {
		result.Reasons = []string{why}
		return result, nil
	}
	gpus, err := getGPUInfo()
	if err != nil {
		return BestFitResponse{}, fmt.Errorf("best fit GPU snapshot failed: %w", err)
	}
	if len(gpus) == 0 {
		result.Status = "cannot_fit"
		result.Reasons = []string{"No GPUs detected."}
		return result, nil
	}
	containers, err := snapshotManagedContainersFn()
	if err != nil {
		return BestFitResponse{}, fmt.Errorf("best fit allocation snapshot failed: %w", err)
	}
	// Server and download containers both carry a model label. Use the cache
	// helper's filtered download list rather than treating every running server
	// for this model as an in-progress download.
	if downloadContainerForModel(containers, req.Model) != "" {
		result.Reasons = []string{"The selected model is still downloading; wait for it to finish."}
		return result, nil
	}
	return planBestFit(req, m, gpus, activeModelsFromContainers(containers)), nil
}

func unsupportedBestFitConstraints(c BestFitConstraints) string {
	if c.DType != "" && c.DType != "auto" {
		return "Explicit compute dtype overrides require manual sizing; Best fit will not change them."
	}
	if c.ParallelismMode == "pipeline" || c.ExpertParallel {
		return "Pipeline/expert parallel layouts require manual sizing; Best fit will not change them."
	}
	if c.CPUOffloadGB != "" && c.CPUOffloadGB != "0" {
		return "CPU offload requires manual sizing; Best fit will not change it."
	}
	if c.HasExtraArgs || c.Speculative || c.LanguageModelOnly {
		return "Extra vLLM arguments, speculative decoding, or multimodal overrides require manual sizing; Best fit will not erase them."
	}
	return ""
}

// Runtime reserve: max(1 GiB, 5% of total) for graphs/activations. Host reserve:
// max(256 MiB, 3% of total) outside vLLM for display/volatile workloads. KV gets
// 10% allocator slack, rounded to 16 tokens, and a 1 GiB viable-pool floor.
// These conservative policy constants require hardware calibration, not claims
// of universal accuracy.
func bestFitReserves(g GPUInfo) (runtime, host uint64) {
	return max(bytesPerGiB, g.MemoryTotal/20), max(bytesPerGiB/4, uint64(float64(g.MemoryTotal)*bestFitHostReserveFraction))
}

// bestFitHostReserveFraction is the share of each GPU kept outside vLLM. The
// combined gpu_memory_utilization of containers sharing a GPU may not exceed
// 1 - bestFitHostReserveFraction, in Best fit and in launch preflight alike.
const bestFitHostReserveFraction = 0.03

// maxCombinedGPUUtilization is the most utilization all servers on one GPU
// may claim together.
const maxCombinedGPUUtilization = 1 - bestFitHostReserveFraction

// occupiesGPUs reports whether a server container in this state holds its
// GPUs' memory (or will again without a new launch preflight).
func occupiesGPUs(state string) bool {
	return strings.EqualFold(state, "running") || strings.EqualFold(state, "restarting") || strings.EqualFold(state, "paused")
}

func evaluateBestFitPlacement(m sizingModel, gpus []GPUInfo, tokens int, util float64) ([]BestFitGPUResource, error) {
	if len(gpus) == 0 {
		return nil, validationError("no GPUs selected")
	}
	if err := m.KV.tpHeadsCompatible(m.AttentionHeads, len(gpus)); err != nil {
		return nil, err
	}
	rounded := ((tokens + 15) / 16) * 16
	requirement, err := modelMemoryRequirement(m.Weights, m.KV, len(gpus), rounded, 0)
	if err != nil {
		return nil, err
	}
	kvSlack := requirement.KVBytes / 10
	if requirement.KVBytes > ^uint64(0)-kvSlack {
		return nil, validationError("KV reserve overflows")
	}
	kv := max(minKVCacheBytesPerGPU, requirement.KVBytes+kvSlack)
	resources := make([]BestFitGPUResource, 0, len(gpus))
	for _, g := range gpus {
		runtime, host := bestFitReserves(g)
		budget := uint64(float64(g.MemoryTotal) * util)
		if g.MemoryFree > g.MemoryTotal || g.MemoryTotal == 0 {
			return nil, validationError("GPU %d has invalid memory metadata", g.ID)
		}
		if g.MemoryFree < host || budget > g.MemoryFree-host {
			return nil, validationError("GPU %d cannot reserve this utilization with host headroom", g.ID)
		}
		if requirement.WeightsBytes > budget || runtime > budget-requirement.WeightsBytes || kv > budget-requirement.WeightsBytes-runtime {
			return nil, validationError("GPU %d lacks memory for weights, KV cache, and runtime reserve", g.ID)
		}
		resources = append(resources, BestFitGPUResource{g.ID, g.MemoryTotal, g.MemoryFree, budget, requirement.WeightsBytes, kv, runtime, budget - requirement.WeightsBytes - kv - runtime, host})
	}
	return resources, nil
}

func bestFitCommitted(gpus []GPUInfo, active []ActiveModel) map[int]float64 {
	committed := map[int]float64{}
	for _, m := range active {
		if !occupiesGPUs(m.State) {
			continue
		}
		util, err := parseGPUMemoryUtilization(m.MemUtil)
		if err != nil {
			util = 1
		}
		if m.GPUIDs == "" || m.GPUIDs == "all" {
			// Legacy all/unknown pinning: conservatively reserve on every visible GPU,
			// rather than invent device IDs or assume the first N devices.
			for _, g := range gpus {
				committed[g.ID] += util
			}
			continue
		}
		ids := activeModelGPUIDs(m, len(gpus))
		if len(ids) == 0 {
			for _, g := range gpus {
				committed[g.ID] += 1
			}
			continue
		}
		for _, id := range ids {
			committed[id] += util
		}
	}
	return committed
}

// At most 64 prefixes per homogeneous GPU group (and at most 64 devices total).
// Choose higher available reservation budgets first; do not sum unlike devices
// or search an exponential set of combinations.
func bestFitPlacements(req BestFitRequest, gpus []GPUInfo, committed map[int]float64) [][]GPUInfo {
	sorted := append([]GPUInfo(nil), gpus...)
	capacity := func(g GPUInfo) float64 {
		_, host := bestFitReserves(g)
		if g.MemoryFree <= host || g.MemoryTotal == 0 {
			return 0
		}
		return math.Max(0, math.Min(.9, math.Min(maxCombinedGPUUtilization-committed[g.ID], float64(g.MemoryFree-host)/float64(g.MemoryTotal))))
	}
	sort.Slice(sorted, func(i, j int) bool {
		a, b := capacity(sorted[i]), capacity(sorted[j])
		if a != b {
			return a > b
		}
		return sorted[i].ID < sorted[j].ID
	})
	if req.GPUMode == "selected" {
		byID := map[int]GPUInfo{}
		for _, g := range sorted {
			byID[g.ID] = g
		}
		chosen := []GPUInfo{}
		for _, id := range req.GPUIDs {
			g, ok := byID[id]
			if !ok {
				return nil
			}
			chosen = append(chosen, g)
		}
		return [][]GPUInfo{chosen}
	}
	groups := map[string][]GPUInfo{}
	keys := []string{}
	for _, g := range sorted {
		key := fmt.Sprintf("%s/%d/%s", g.Name, g.MemoryTotal, g.ComputeCapability)
		if _, ok := groups[key]; !ok {
			keys = append(keys, key)
		}
		groups[key] = append(groups[key], g)
	}
	placements := [][]GPUInfo{}
	for _, key := range keys {
		group := groups[key]
		for n := 1; n <= len(group); n++ {
			placements = append(placements, group[:n])
		}
	}
	return placements
}

// planBestFit sizes placements only on GPUs whose memory nvidia-smi reported;
// GPUs with unknown memory are left out and named in a warning.
func planBestFit(req BestFitRequest, m sizingModel, gpus []GPUInfo, active []ActiveModel) BestFitResponse {
	known := make([]GPUInfo, 0, len(gpus))
	var unknownIDs []string
	for _, g := range gpus {
		if g.MemoryUnknown {
			unknownIDs = append(unknownIDs, strconv.Itoa(g.ID))
			continue
		}
		known = append(known, g)
	}
	result := planBestFitKnownMemory(req, m, known, gpus, active)
	if len(unknownIDs) > 0 {
		result.Warnings = append(result.Warnings, fmt.Sprintf("GPU %s reports memory as unknown and was left out of sizing.", strings.Join(unknownIDs, ", ")))
	}
	return result
}

func planBestFitKnownMemory(req BestFitRequest, m sizingModel, gpus []GPUInfo, allGPUs []GPUInfo, active []ActiveModel) BestFitResponse {
	result := bestFitBase(req)
	result.Targets.ModelContextLimit = m.KV.DefaultMaxModelLen
	if why := unsupportedBestFitConstraints(req.Constraints); why != "" {
		result.Reasons = []string{why}
		return result
	}
	if len(gpus) > 64 {
		result.Reasons = []string{"Automatic sizing supports at most 64 visible GPUs."}
		return result
	}
	target := result.Targets.PreferredContext
	if req.TypicalTokens > min(target, m.KV.DefaultMaxModelLen) {
		result.Status = "cannot_fit"
		result.Reasons = []string{"Typical tokens per request exceed the requested or supported context; adjust the workload assumptions."}
		return result
	}
	if req.Constraints.MaxNumSeqs > 0 && req.Constraints.MaxNumSeqs < req.ConcurrentRequests {
		result.Status = "cannot_fit"
		result.Reasons = []string{"Expected concurrency exceeds Max Num Seqs. Adjust that scheduler limit explicitly first."}
		return result
	}
	committed := bestFitCommitted(allGPUs, active)
	placements := bestFitPlacements(req, gpus, committed)
	if len(placements) == 0 {
		result.Status = "cannot_fit"
		result.Reasons = []string{"The constrained GPU IDs are unavailable."}
		return result
	}
	tiers := []int{2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144}
	// The native model limit can sit between practical tiers (e.g. 40,960).
	// Consider it without exceeding the purpose ceiling or automatic 2K floor.
	if limit := m.KV.DefaultMaxModelLen; limit >= tiers[0] && limit <= target {
		tiers = append(tiers, limit)
	}
	if req.Purpose == "custom" {
		tiers = append(tiers, target)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(tiers)))
	lastReason := "No compatible GPU placement has enough memory."
	for _, ctx := range tiers {
		if ctx > target || ctx > m.KV.DefaultMaxModelLen || ctx < req.TypicalTokens {
			continue
		}
		live := max(ctx, req.ConcurrentRequests*req.TypicalTokens)
		var best *BestFitProposal
		var bestResources []BestFitGPUResource
		bestUtil := 2.0
		for _, placement := range placements {
			kv := m.KV
			compatible := true
			for _, g := range placement {

				if !g.ComputeCapabilityAtLeast(7, 0) {
					compatible = false
					lastReason = "GPU compute capability is missing or too old to assess automatic deployment."
				}
				if strings.EqualFold(m.ComputeDType, "bfloat16") && !g.ComputeCapabilityAtLeast(8, 0) {
					compatible = false
					lastReason = "The model uses bfloat16, which needs compute capability 8.0+; choose dtype explicitly and deploy manually on older GPUs."
				}
				if (m.Quantization == "awq" || m.Quantization == "gptq") && !g.ComputeCapabilityAtLeast(7, 5) {
					compatible = false
					lastReason = "Automatic AWQ/GPTQ sizing conservatively requires compute capability 7.5+."
				}
				if (m.Quantization == "fp8" || req.Constraints.KVCacheDType != "" && req.Constraints.KVCacheDType != "auto") && !g.ComputeCapabilityAtLeast(8, 9) {
					compatible = false
					lastReason = "FP8 sizing requires compute capability 8.9+ on every selected GPU."
				}
			}
			if !compatible {
				continue
			}
			kv.DTypeBytes = kvCacheDTypeElementBytes(req.Constraints.KVCacheDType, kv.DTypeBytes)
			// Empty cache dtype means auto, not an implicit FP8 conversion.
			if req.Constraints.KVCacheDType == "" {
				kv.DTypeBytes = m.KV.DTypeBytes
			}
			candidate := m
			candidate.KV = kv
			for percent := 5; percent <= 90; percent++ {
				util := float64(percent) / 100
				allowed := true
				for _, g := range placement {
					if util+committed[g.ID] > maxCombinedGPUUtilization+1e-9 {
						allowed = false
					}
				}
				if !allowed {
					continue
				}
				resources, err := evaluateBestFitPlacement(candidate, placement, live, util)
				if err != nil {
					lastReason = err.Error()
					continue
				}
				if best == nil || len(placement) < best.GPUs || (len(placement) == best.GPUs && util < bestUtil) {
					ids := []int{}
					for _, g := range placement {
						ids = append(ids, g.ID)
					}
					sort.Ints(ids)
					best = &BestFitProposal{len(ids), ids, "tensor", strconv.FormatFloat(util, 'f', 2, 64), ctx}
					bestResources = resources
					bestUtil = util
				}
				break
			}
		}
		if best == nil {
			continue
		}
		result.Proposal = best
		result.Resources = bestResources
		result.Confidence = "conservative_estimate"
		result.Status = "recommended"
		result.Assumptions.LiveTokens = live
		result.Targets.ProposedContext = ctx
		result.Targets.ContextOutcome = "met"
		result.Targets.WorkloadOutcome = "met_under_assumptions"
		result.Reasons = []string{fmt.Sprintf("%s context fits the estimated workload using %d GPU(s), with runtime and host reserves.", formatContext(ctx), best.GPUs), "Among evaluated placements at this context, prefer fewer GPUs, then lower reserved utilization; automatic placement uses compatible homogeneous GPU groups."}
		if ctx < target {
			result.Status = "limited_context"
			if req.Purpose == "custom" {
				result.Status = "requested_target_not_met"
			}
			result.Targets.ContextOutcome = "below_preferred"
			if m.KV.DefaultMaxModelLen < target {
				result.Reasons = append(result.Reasons, fmt.Sprintf("The model's validated context limit is %d tokens; no automatic context extension is attempted.", m.KV.DefaultMaxModelLen))
			}
			result.Reasons = append(result.Reasons, "A larger requested/preferred tier could not be placed within the current model, memory, compatibility, and workload constraints.")
		}
		result.Warnings = append(result.Warnings, "Runtime reserves are policy estimates, not hardware-calibrated guarantees. Verify vLLM startup capacity for your model.")
		return result
	}
	result.Status = "cannot_fit"
	result.Targets.WorkloadOutcome = "not_met"
	result.Reasons = []string{lastReason, "No practical context tier fits the current model, selected GPUs, and workload. Try a smaller model, free GPU memory, adjust constraints, or use manual deployment."}
	if m.KV.DefaultMaxModelLen < target {
		result.Reasons = append(result.Reasons, fmt.Sprintf("Model context limit: %d tokens.", m.KV.DefaultMaxModelLen))
	}
	return result
}

func formatContext(tokens int) string { return fmt.Sprintf("%d-token", tokens) }
