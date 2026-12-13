package api

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	cerrdefs "github.com/containerd/errdefs"
	"github.com/moby/moby/api/pkg/stdcopy"
	"github.com/moby/moby/api/types/container"
	"github.com/moby/moby/api/types/network"
	dockerclient "github.com/moby/moby/client"
)

const (
	modelHealthCheckTimeout = 5 * time.Second
)

type startManagedServerArgs struct {
	containerName           string
	labels                  map[string]string
	launchSpec              LaunchSpec
	hfCache                 string
	hfToken                 string
	enableCUDACompatibility bool
	hfHubOffline            bool
	effectiveAPIKey         string
	port                    int
	hostBindAddr            netip.Addr
	gpuFlag                 string
	cpuOffloadGBValue       int
	closeReservedPort       func()
}

var (
	snapshotManagedContainersFn = snapshotManagedVLLMContainers
	startManagedServerFn        = startManagedServerContainer
	restartContainerFn          = restartManagedContainer
)

func validateGPUSelection(gpus int, gpuIds string) (string, []GPUInfo, error) {
	gpuList, err := RequireDetectedGPUs()
	if err != nil {
		return "", nil, err
	}
	if gpus > len(gpuList) {
		return "", nil, validationError("requested %d GPUs, but only %d are available on this server", gpus, len(gpuList))
	}

	gpuIds = strings.TrimSpace(gpuIds)
	if gpuIds == "" || gpuIds == "all" {
		sort.Slice(gpuList, func(i, j int) bool {
			return gpuList[i].ID < gpuList[j].ID
		})
		selected := gpuList[:gpus]

		// Never pass --gpus all to Docker — it gives the container
		// visibility into every GPU on the host, not just the TP-assigned ones.
		// Convert to an explicit device list so the container is scoped correctly
		// and our VRAM/overlap preflight matches what the container actually sees.
		ids := make([]string, len(selected))
		for i, g := range selected {
			ids[i] = strconv.Itoa(g.ID)
		}
		return fmt.Sprintf("device=%s", strings.Join(ids, ",")), selected, nil
	}

	available := make(map[int]GPUInfo, len(gpuList))
	for _, gpu := range gpuList {
		available[gpu.ID] = gpu
	}

	parts := strings.Split(gpuIds, ",")
	seen := make(map[int]bool, len(parts))
	ids := make([]int, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return "", nil, validationError("gpu_ids must be 'all' or comma-separated GPU IDs")
		}

		id, err := strconv.Atoi(part)
		if err != nil || id < 0 {
			return "", nil, validationError("invalid GPU ID: %s", part)
		}
		if _, ok := available[id]; !ok {
			return "", nil, validationError("GPU ID %d is not available on this server", id)
		}
		if seen[id] {
			return "", nil, validationError("duplicate GPU ID: %d", id)
		}
		seen[id] = true
		ids = append(ids, id)
	}

	if len(ids) != gpus {
		return "", nil, validationError("gpu_ids contains %d GPUs, but tensor parallel size is %d", len(ids), gpus)
	}

	sort.Ints(ids)
	values := make([]string, len(ids))
	selected := make([]GPUInfo, len(ids))
	for i, id := range ids {
		values[i] = strconv.Itoa(id)
		selected[i] = available[id]
	}
	return fmt.Sprintf("device=%s", strings.Join(values, ",")), selected, nil
}

func containerLabels(metadata container.InspectResponse) map[string]string {
	if metadata.Config == nil {
		return nil
	}
	return metadata.Config.Labels
}

func isManagedContainer(labels map[string]string) bool {
	return labels[managedContainerLabel] == "true" || labels["app"] == "vllm-manager"
}

func isManagedServerContainer(labels map[string]string) bool {
	if !isManagedContainer(labels) {
		return false
	}
	kind := labels[containerKindLabel]
	return kind == "" || kind == containerKindServer
}

type managedVLLMContainer struct {
	id       string
	name     string
	state    string
	metadata container.InspectResponse
	labels   map[string]string
}

// listManagedVLLMContainers enumerates all vllm-manager-owned containers with a
// single docker list followed by one inspect per container. Callers derive
// active models, managed container names, and download lookups from this one
// snapshot instead of repeatedly re-listing and re-inspecting the daemon.
func listManagedVLLMContainers(ctx context.Context, cli *dockerclient.Client) ([]managedVLLMContainer, error) {
	containers, err := listContainers(ctx, cli)
	if err != nil {
		return nil, fmt.Errorf("docker container list failed: %v", err)
	}

	var result []managedVLLMContainer
	for _, item := range containers {
		name := dockerContainerName(item)
		if name == "" || !strings.HasPrefix(name, "vllm-") {
			continue
		}
		metadata, err := inspectContainer(ctx, cli, item.ID)
		if err != nil {
			continue
		}
		labels := containerLabels(metadata)
		if !isManagedContainer(labels) {
			continue
		}
		result = append(result, managedVLLMContainer{
			id:       item.ID,
			name:     name,
			state:    string(item.State),
			metadata: metadata,
			labels:   labels,
		})
	}
	return result, nil
}

// snapshotManagedVLLMContainers takes a single docker snapshot of all managed
// vLLM containers.
func snapshotManagedVLLMContainers() ([]managedVLLMContainer, error) {
	var containers []managedVLLMContainer
	err := withDockerClient(execTimeoutShort, func(ctx context.Context, cli *dockerclient.Client) error {
		result, err := listManagedVLLMContainers(ctx, cli)
		containers = result
		return err
	})
	return containers, err
}

func managedContainerNames(containers []managedVLLMContainer) []string {
	names := make([]string, 0, len(containers))
	for _, vc := range containers {
		names = append(names, vc.name)
	}
	sort.Strings(names)
	return names
}

// buildActiveModel converts an inspected container into an ActiveModel. It
// returns false for anything that is not a managed vLLM server container
// (download containers hold no GPU allocation or server port and must not
// poison GPU overlap accounting or the UI model table).
func buildActiveModel(vc managedVLLMContainer) (ActiveModel, bool) {
	if !isManagedServerContainer(vc.labels) || strings.HasPrefix(vc.name, "vllm-download-") {
		return ActiveModel{}, false
	}

	metadata := vc.metadata
	args := metadata.Args
	if metadata.Config != nil && len(args) == 0 {
		args = metadata.Config.Cmd
	}
	var deviceRequests []container.DeviceRequest
	if metadata.HostConfig != nil {
		deviceRequests = metadata.HostConfig.DeviceRequests
	}

	model := ActiveModel{
		ContainerID:               vc.id,
		ContainerName:             vc.name,
		Model:                     vc.name, // fallback
		ServedModelName:           "",
		Port:                      "unknown",
		GPUs:                      "unknown",
		GPUIDs:                    "all",
		MemUtil:                   "unknown",
		MaxLen:                    "default",
		MaxNumSeqs:                "default",
		CPUOffloadGB:              "0",
		DType:                     "auto",
		ParallelismMode:           ParallelismTensor,
		KVCacheDType:              "auto",
		ToolParser:                "disabled",
		TokenizerMode:             "auto",
		ReasoningParser:           "disabled",
		TrustRemoteCode:           false,
		DisableFlashInferAutotune: false,
		BlockSize:                 "default",
		MoeBackend:                "auto",
		ExpertParallel:            false,
		SpeculativeConfig:         "",
		ExtraVLLMArgs:             []string{},
		BindIP:                    "unknown",
		MetricsTarget:             "unknown",
		APIUrl:                    "unknown",
		IsReady:                   false,
		State:                     vc.state,
		Exposure:                  strings.TrimSpace(vc.labels[containerExposureLabel]),
		LaunchSpecVersion:         strings.TrimSpace(vc.labels[containerLaunchSpecVersionLabel]),
	}

	hasLaunchSpec := false
	if spec, ok := launchSpecFromLabels(vc.labels); ok {
		model.LaunchSpec = &spec
		applyLaunchSpecToActiveModel(&model, spec)
		hasLaunchSpec = true
	}

	if vc.labels[containerModelLabel] != "" {
		model.Model = vc.labels[containerModelLabel]
	}

	var env []string
	if metadata.Config != nil {
		env = metadata.Config.Env
	}
	model.APIKey = apiKeyFromContainer(env, args)

	for i := 0; i < len(args); i++ {
		if hasLaunchSpec {
			continue
		}
		if args[i] == "--model" && i+1 < len(args) && vc.labels[containerModelLabel] == "" {
			model.Model = args[i+1]
		}
		if args[i] == "--served-model-name" && i+1 < len(args) {
			model.ServedModelName = args[i+1]
		}
		if args[i] == "--port" && i+1 < len(args) {
			model.Port = args[i+1]
		}
		if args[i] == "--tensor-parallel-size" && i+1 < len(args) {
			model.GPUs = args[i+1]
			model.ParallelismMode = ParallelismTensor
		}
		if args[i] == "--pipeline-parallel-size" && i+1 < len(args) {
			model.GPUs = args[i+1]
			model.ParallelismMode = ParallelismPipeline
		}
		if args[i] == "--gpu-memory-utilization" && i+1 < len(args) {
			model.MemUtil = args[i+1]
		}
		if args[i] == "--max-model-len" && i+1 < len(args) {
			model.MaxLen = args[i+1]
		}
		if args[i] == "--max-num-seqs" && i+1 < len(args) {
			model.MaxNumSeqs = args[i+1]
		}
		if args[i] == "--cpu-offload-gb" && i+1 < len(args) {
			model.CPUOffloadGB = args[i+1]
		}
		if args[i] == "--dtype" && i+1 < len(args) {
			model.DType = args[i+1]
		}
		if args[i] == "--kv-cache-dtype" && i+1 < len(args) {
			model.KVCacheDType = args[i+1]
		}
		if args[i] == "--tool-call-parser" && i+1 < len(args) {
			model.ToolParser = args[i+1]
		}
		if args[i] == "--tokenizer-mode" && i+1 < len(args) {
			model.TokenizerMode = args[i+1]
		}
		if args[i] == "--reasoning-parser" && i+1 < len(args) {
			model.ReasoningParser = args[i+1]
		}
		if args[i] == "--trust-remote-code" {
			model.TrustRemoteCode = true
		}
		if args[i] == "--no-enable-flashinfer-autotune" {
			model.DisableFlashInferAutotune = true
		}
		if args[i] == "--block-size" && i+1 < len(args) {
			model.BlockSize = args[i+1]
		}
		if args[i] == "--moe-backend" && i+1 < len(args) {
			model.MoeBackend = args[i+1]
		}
		if args[i] == "--enable-expert-parallel" {
			model.ExpertParallel = true
		}
		if args[i] == "--speculative-config" && i+1 < len(args) {
			model.SpeculativeConfig = args[i+1]
		}
		if flag, value, hasInlineValue := splitFlagValue(args[i]); strings.HasPrefix(flag, "--") {
			if spec, ok := allowedExtraVLLMFlags[flag]; ok {
				model.ExtraVLLMArgs = append(model.ExtraVLLMArgs, flag)
				if spec.hasValue {
					if !hasInlineValue && i+1 < len(args) {
						value = args[i+1]
						i++
					}
					if strings.TrimSpace(value) != "" {
						model.ExtraVLLMArgs = append(model.ExtraVLLMArgs, value)
					}
				}
			}
		}
	}

	// Parse actual GPU IDs from DeviceRequests (--gpus device=0,1 → DeviceIDs: ["0","1"]).
	// If DeviceIDs is empty, the container was launched with --gpus all.
	for _, dr := range deviceRequests {
		if len(dr.DeviceIDs) > 0 {
			model.GPUIDs = strings.Join(dr.DeviceIDs, ",")
		}
		// else: GPUIDs stays "all"
	}

	if model.Port != "unknown" {
		model.BindIP = hostBindIPFromMetadata(metadata, model.Port)
		if model.BindIP == "" {
			model.BindIP = "unknown"
		}
		model.MetricsTarget = metricsTargetForModel(model.BindIP, model.Port)
		model.APIUrl = fmt.Sprintf("http://localhost:%s/v1", model.Port)

		// Vision Heuristics.
		lower := strings.ToLower(model.Model)
		if strings.Contains(lower, "vl") || strings.Contains(lower, "vision") || strings.Contains(lower, "llava") || strings.Contains(lower, "pixtral") {
			model.Arch = "Vision + Text"
		} else {
			model.Arch = "Text-Only"
		}
	}

	return model, true
}

func launchSpecFromLabels(labels map[string]string) (LaunchSpec, bool) {
	if strings.TrimSpace(labels[containerLaunchSpecVersionLabel]) != LaunchSpecVersion {
		return LaunchSpec{}, false
	}
	raw := strings.TrimSpace(labels[containerLaunchSpecLabel])
	if raw == "" {
		return LaunchSpec{}, false
	}
	var spec LaunchSpec
	if err := json.Unmarshal([]byte(raw), &spec); err != nil {
		return LaunchSpec{}, false
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &fields); err != nil {
		return LaunchSpec{}, false
	}
	if _, ok := fields["enable_prefix_caching"]; !ok {
		spec.EnablePrefixCaching = true
	}
	return spec, true
}

func applyLaunchSpecToActiveModel(model *ActiveModel, spec LaunchSpec) {
	model.Model = spec.Model
	model.ServedModelName = spec.ServedModelName
	model.Port = strconv.Itoa(spec.Port)
	model.GPUs = strconv.Itoa(spec.GPUs)
	model.GPUIDs = spec.GPUIDs
	model.MemUtil = spec.MemUtil
	model.MaxLen = emptyStringAs(spec.MaxLen, "default")
	model.MaxNumSeqs = emptyStringAs(spec.MaxNumSeqs, "default")
	model.CPUOffloadGB = emptyStringAs(spec.CPUOffloadGB, "0")
	model.DType = emptyStringAs(spec.DType, "auto")
	model.ParallelismMode = emptyStringAs(spec.ParallelismMode, ParallelismTensor)
	model.KVCacheDType = emptyStringAs(spec.KVCacheDType, "auto")
	model.ToolParser = emptyStringAs(spec.ToolParser, "disabled")
	model.TokenizerMode = emptyStringAs(spec.TokenizerMode, "auto")
	model.ReasoningParser = emptyStringAs(spec.ReasoningParser, "disabled")
	model.TrustRemoteCode = spec.TrustRemoteCode
	model.EnablePrefixCaching = spec.EnablePrefixCaching
	model.DisableFlashInferAutotune = spec.DisableFlashInferAutotune
	model.BlockSize = emptyStringAs(spec.BlockSize, "default")
	model.MoeBackend = emptyStringAs(spec.MoeBackend, "auto")
	model.ExpertParallel = spec.ExpertParallel
	model.SpeculativeConfig = spec.SpeculativeConfig
	model.ExtraVLLMArgs = append([]string(nil), spec.ExtraVLLMArgs...)
	model.BindIP = emptyStringAs(spec.BindIP, "unknown")
}

func emptyStringAs(value string, fallback string) string {
	if strings.TrimSpace(value) == "" {
		return fallback
	}
	return value
}

func serverContainerLabels(model string, exposure string, spec LaunchSpec) (map[string]string, error) {
	specBytes, err := json.Marshal(spec)
	if err != nil {
		return nil, fmt.Errorf("failed to encode launch spec: %v", err)
	}
	return map[string]string{
		"app":                           "vllm-manager",
		managedContainerLabel:           "true",
		containerKindLabel:              containerKindServer,
		containerModelLabel:             model,
		containerExposureLabel:          exposure,
		containerLaunchSpecVersionLabel: LaunchSpecVersion,
		containerLaunchSpecLabel:        string(specBytes),
		"vllm-manager.version":          ManagerVersion,
	}, nil
}

func hostBindIPFromMetadata(metadata container.InspectResponse, port string) string {
	if metadata.HostConfig != nil {
		for _, bindings := range metadata.HostConfig.PortBindings {
			for _, binding := range bindings {
				if binding.HostPort == port && binding.HostIP.IsValid() {
					return binding.HostIP.String()
				}
			}
		}
	}
	if metadata.NetworkSettings != nil {
		for _, bindings := range metadata.NetworkSettings.Ports {
			for _, binding := range bindings {
				if binding.HostPort == port {
					if binding.HostIP.IsValid() {
						return binding.HostIP.String()
					}
				}
			}
		}
	}
	return ""
}

func metricsTargetForModel(bindIP string, port string) string {
	bindIP = strings.TrimSpace(bindIP)
	port = strings.TrimSpace(port)
	if bindIP == "" || bindIP == "unknown" || port == "" || port == "unknown" {
		return ""
	}
	if addr, err := netip.ParseAddr(bindIP); err == nil {
		if addr.IsUnspecified() {
			if addr.Is6() {
				return net.JoinHostPort("::1", port)
			}
			return net.JoinHostPort("127.0.0.1", port)
		}
		return net.JoinHostPort(addr.String(), port)
	}
	return net.JoinHostPort(bindIP, port)
}

func activeModelsFromContainers(containers []managedVLLMContainer) []ActiveModel {
	var models []ActiveModel
	for _, vc := range containers {
		if model, ok := buildActiveModel(vc); ok {
			models = append(models, model)
		}
	}
	return models
}

// activeModelsNoHealth returns active server models without the per-container
// HTTP readiness probes. Internal callers that only need GPU assignments (GPU
// overlap and cache-deletion checks) use this to avoid the health-check
// round-trips that GetActiveModels performs for the UI.
func activeModelsNoHealth() ([]ActiveModel, error) {
	containers, err := snapshotManagedVLLMContainers()
	if err != nil {
		return nil, err
	}
	return activeModelsFromContainers(containers), nil
}

// GetManagedModelByContainerID returns metadata for a managed serving
// container without running readiness probes. containerID may be a full ID,
// short ID, or container name.
func GetManagedModelByContainerID(containerID string) (ActiveModel, bool, error) {
	containerID = strings.TrimSpace(strings.TrimPrefix(containerID, "/"))
	if containerID == "" {
		return ActiveModel{}, false, validationError("container id is required")
	}
	containers, err := snapshotManagedVLLMContainers()
	if err != nil {
		return ActiveModel{}, false, err
	}
	vc, found, err := findManagedContainer(containers, containerID)
	if err != nil {
		return ActiveModel{}, false, err
	}
	if !found {
		return ActiveModel{}, false, nil
	}
	model, ok := buildActiveModel(vc)
	return model, ok, nil
}

// minContainerIDPrefix is the shortest ID prefix findManagedContainer
// accepts (Docker's own short IDs are 12 characters).
const minContainerIDPrefix = 12

// findManagedContainer locates a container in a snapshot. An exact name or
// full ID wins; otherwise a unique ID prefix of at least 12 characters
// matches. Empty input never matches, and a prefix that matches more than one
// container is an error.
func findManagedContainer(containers []managedVLLMContainer, containerID string) (managedVLLMContainer, bool, error) {
	if containerID == "" {
		return managedVLLMContainer{}, false, nil
	}
	for _, vc := range containers {
		if vc.id == containerID || vc.name == containerID {
			return vc, true, nil
		}
	}
	if len(containerID) < minContainerIDPrefix {
		return managedVLLMContainer{}, false, nil
	}
	var match managedVLLMContainer
	matches := 0
	for _, vc := range containers {
		if strings.HasPrefix(vc.id, containerID) {
			match = vc
			matches++
		}
	}
	if matches > 1 {
		return managedVLLMContainer{}, false, validationError("ambiguous container id %q matches %d containers", containerID, matches)
	}
	return match, matches == 1, nil
}

func GetActiveModels(vllmAPIKey, hfCache string) ([]ActiveModel, error) {
	models, err := activeModelsNoHealth()
	if err != nil {
		return nil, err
	}
	for i := range models {
		estimate, estimateErr := GetModelKVCacheEstimate(hfCache, models[i].Model)
		if estimate.IsMultimodal {
			models[i].Arch = "Vision + Text"
		} else if estimateErr == nil || estimate.ModelType != "" {
			models[i].Arch = "Text-Only"
		}
	}
	healthCheckActiveModels(models, vllmAPIKey)
	return models, nil
}

// GetServerContainersUsingAPIKey returns managed server containers, running or
// stopped, that were launched with the given vLLM --api-key.
func GetServerContainersUsingAPIKey(apiKey string) ([]ActiveModel, error) {
	apiKey = strings.TrimSpace(apiKey)
	if apiKey == "" {
		return nil, nil
	}
	models, err := activeModelsNoHealth()
	if err != nil {
		return nil, err
	}
	var matches []ActiveModel
	for _, model := range models {
		if model.APIKey == apiKey {
			matches = append(matches, model)
		}
	}
	return matches, nil
}

// GetServerAPIKeyByPort returns the --api-key currently configured on the
// managed server container bound to port. It is used by the proxy for legacy
// containers that were launched with direct vLLM authentication before proxy
// mode was enabled.
func GetServerAPIKeyByPort(port int) (string, error) {
	if port <= 0 {
		return "", nil
	}
	models, err := activeModelsNoHealth()
	if err != nil {
		return "", err
	}
	for _, model := range models {
		modelPort, err := strconv.Atoi(strings.TrimSpace(model.Port))
		if err != nil || modelPort != port {
			continue
		}
		return strings.TrimSpace(model.APIKey), nil
	}
	return "", nil
}

type activeModelHealthResult struct {
	index  int
	ready  bool
	maxLen string
}

var activeModelHealthProbe = dockerActiveModelHealthProbe

func healthCheckActiveModels(models []ActiveModel, fallbackAPIKey string) {
	results := make(chan activeModelHealthResult, len(models))
	launched := 0
	for i := range models {
		if models[i].Port == "unknown" || models[i].State != "running" || models[i].ContainerID == "" {
			continue
		}
		effectiveKey := models[i].APIKey
		if effectiveKey == "" {
			effectiveKey = fallbackAPIKey
		}
		go func(index int, containerID string, bindIP string, port string, currentMaxLen string, apiKey string) {
			result := activeModelHealthResult{index: index}
			result.ready, result.maxLen = activeModelHealthProbe(containerID, bindIP, port, currentMaxLen, apiKey)
			select {
			case results <- result:
			default:
			}
		}(i, models[i].ContainerID, models[i].BindIP, models[i].Port, models[i].MaxLen, effectiveKey)
		launched++
	}

	for i := 0; i < launched; i++ {
		result := <-results
		models[result.index].IsReady = result.ready
		if result.maxLen != "" {
			models[result.index].MaxLen = result.maxLen
		}
	}
}

// probeHostForBindIP returns the address the manager should dial to reach a
// container port published on bindIP, or "" when it isn't published on the
// host.
func probeHostForBindIP(bindIP string) string {
	addr, err := netip.ParseAddr(strings.TrimSpace(bindIP))
	if err != nil {
		return ""
	}
	if addr.IsUnspecified() {
		if addr.Is6() {
			return "::1"
		}
		return "127.0.0.1"
	}
	return addr.String()
}

type modelsResponse struct {
	Data []struct {
		MaxModelLen int `json:"max_model_len"`
	} `json:"data"`
}

func maxLenFromModelsBody(body []byte) string {
	var resp modelsResponse
	if err := json.Unmarshal(body, &resp); err == nil && len(resp.Data) > 0 {
		return strconv.Itoa(resp.Data[0].MaxModelLen)
	}
	return ""
}

// dockerActiveModelHealthProbe checks /v1/models. When the port is published
// on the host it probes over HTTP from the manager process; otherwise it
// falls back to `docker exec curl`, passing the Authorization header on stdin
// (`-H @-`) so the key never appears in a process argv.
func dockerActiveModelHealthProbe(containerID string, bindIP string, port string, currentMaxLen string, apiKey string) (bool, string) {
	if host := probeHostForBindIP(bindIP); host != "" {
		return httpActiveModelHealthProbe(host, port, currentMaxLen, apiKey)
	}
	return execActiveModelHealthProbe(containerID, port, currentMaxLen, apiKey)
}

func httpActiveModelHealthProbe(host string, port string, currentMaxLen string, apiKey string) (bool, string) {
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+net.JoinHostPort(host, port)+"/v1/models", nil)
	if err != nil {
		return false, ""
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false, ""
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, ""
	}
	if currentMaxLen != "default" {
		return true, ""
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return true, ""
	}
	return true, maxLenFromModelsBody(body)
}

func execActiveModelHealthProbe(containerID string, port string, currentMaxLen string, apiKey string) (bool, string) {
	ready := false
	maxLen := ""
	_ = withDockerClient(modelHealthCheckTimeout, func(dCtx context.Context, cli *dockerclient.Client) error {
		// One request: body to stdout, then the status code on its own line.
		curlArgs := []string{"curl", "-s", "--max-time", "4", "-w", "\n%{http_code}"}
		if apiKey != "" {
			curlArgs = append(curlArgs, "-H", "@-")
		}
		curlArgs = append(curlArgs, fmt.Sprintf("http://127.0.0.1:%s/v1/models", port))

		execCreate, err := cli.ExecCreate(dCtx, containerID, dockerclient.ExecCreateOptions{
			Cmd:          curlArgs,
			AttachStdin:  apiKey != "",
			AttachStdout: true,
			AttachStderr: false,
		})
		if err != nil {
			return err
		}

		attach, err := cli.ExecAttach(dCtx, execCreate.ID, dockerclient.ExecAttachOptions{})
		if err != nil {
			return err
		}
		defer attach.Close()
		if apiKey != "" {
			if _, err := io.WriteString(attach.Conn, "Authorization: Bearer "+apiKey+"\n"); err != nil {
				return err
			}
			if err := attach.CloseWrite(); err != nil {
				return err
			}
		}

		var stdoutBuf bytes.Buffer
		if _, err := stdcopy.StdCopy(&stdoutBuf, io.Discard, attach.Reader); err != nil {
			return err
		}
		out := strings.TrimRight(stdoutBuf.String(), "\n")
		idx := strings.LastIndex(out, "\n")
		body, status := "", out
		if idx >= 0 {
			body, status = out[:idx], out[idx+1:]
		}
		ready = strings.TrimSpace(status) == "200"
		if ready && currentMaxLen == "default" {
			maxLen = maxLenFromModelsBody([]byte(body))
		}
		return nil
	})
	return ready, maxLen
}

func GetVLLMContainerNames() ([]string, error) {
	containers, err := snapshotManagedVLLMContainers()
	if err != nil {
		return nil, err
	}
	return managedContainerNames(containers), nil
}

func normalizeHostBindIP(hostBindIP string) (netip.Addr, error) {
	hostBindIP = strings.TrimSpace(hostBindIP)
	if hostBindIP == "" {
		hostBindIP = "127.0.0.1"
	}
	return ValidateLocalBindIP(hostBindIP)
}

func normalizeContainerExposure(exposure string) (string, error) {
	exposure = strings.TrimSpace(strings.ToLower(exposure))
	if exposure == "" {
		return ContainerExposureDirect, nil
	}
	if exposure != ContainerExposureProxy && exposure != ContainerExposureDirect {
		return "", validationError("container exposure must be %q or %q", ContainerExposureProxy, ContainerExposureDirect)
	}
	return exposure, nil
}

// allowedToolParsers is the explicit allowlist of vLLM tool-call parsers. vLLM
// passes this string to its built-in registry and forwards it to Python, so
// anything outside this set is rejected as a hardening measure.
//
// Updating this list:
//
//  1. Check the vLLM release notes or source for new parser names.
//  2. Add the new parser to this map using the exact name vLLM expects.
//  3. Update the dashboard's LaunchDefaults (which reads this map) so the
//     frontend <select> stays in sync.
//  4. Bump the version label (vllm-manager.version) when releasing.
//
// The list is exposed to the dashboard via LaunchDefaults so the <select> in
// DeployServerCard cannot drift from the backend.
var allowedToolParsers = map[string]struct{}{
	"hermes":             {},
	"llama3_json":        {},
	"mistral":            {},
	"granite":            {},
	"granite4":           {},
	"granite-20b-fc":     {},
	"internlm":           {},
	"jamba":              {},
	"pythonic":           {},
	"python_tool":        {},
	"jinja":              {},
	"guidance":           {},
	"lm_format_enforcer": {},
	"xlam":               {},
	"qwen2":              {},
	"qwen3_coder":        {},
	"qwen3_xml":          {},
	"llama4_pythonic":    {},
	"deepseek_v3":        {},
	"deepseek_v31":       {},
	"deepseek_v4":        {},
	"openai":             {},
	"kimi_k2":            {},
	"hunyuan_a13b":       {},
	"cohere_command3":    {},
	"longcat":            {},
	"glm45":              {},
	"glm47":              {},
	"functiongemma":      {},
	"olmo3":              {},
	"gigachat3":          {},
	"apertus":            {},
}

// allowedToolParserNames returns the allowlist as a sorted slice so the
// dashboard can render an authoritative <select> without re-listing the values
// in two places.
func allowedToolParserNames() []string {
	names := make([]string, 0, len(allowedToolParsers))
	for name := range allowedToolParsers {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

var tokenizerModeOptions = []string{"auto", "hf", "slow", "mistral", "deepseek_v32", "deepseek_v4"}

var allowedReasoningParsers = map[string]struct{}{
	"deepseek_r1":   {},
	"deepseek_v4":   {},
	"ernie_x1":      {},
	"glm45":         {},
	"granite":       {},
	"hunyuan_a13b":  {},
	"mistral":       {},
	"openai_gptoss": {},
	"qwen3":         {},
}

func allowedReasoningParserNames() []string {
	names := make([]string, 0, len(allowedReasoningParsers))
	for name := range allowedReasoningParsers {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

var blockSizeOptions = []int{16, 32, 64, 128, 256, 512}

var moeBackendOptions = []string{
	"aiter",
	"auto",
	"cutlass",
	"deep_gemm",
	"deep_gemm_mega_moe",
	"emulation",
	"flashinfer_b12x",
	"flashinfer_cutedsl",
	"flashinfer_cutlass",
	"flashinfer_trtllm",
	"humming",
	"marlin",
	"triton",
	"triton_unfused",
}

func normalizeDType(dtype string) (string, error) {
	dtype = strings.TrimSpace(strings.ToLower(dtype))
	switch dtype {
	case "", "auto":
		return "auto", nil
	case "bfloat16":
		return dtype, nil
	case "float16", "half":
		return "float16", nil
	case "float", "float32":
		return "float32", nil
	default:
		return "", validationError("unsupported dtype %q; allowed: auto, bfloat16, float16, float32 (aliases: half, float)", dtype)
	}
}

func normalizeParallelismMode(mode string, gpus int) (string, error) {
	mode = strings.TrimSpace(strings.ToLower(mode))
	if mode == "" {
		mode = ParallelismTensor
	}
	if mode != ParallelismTensor && mode != ParallelismPipeline {
		return "", validationError("parallelism mode must be %q or %q", ParallelismTensor, ParallelismPipeline)
	}
	if mode == ParallelismPipeline && gpus < 2 {
		return "", validationError("pipeline parallelism requires at least 2 GPUs")
	}
	return mode, nil
}

// buildVLLMServeArgs builds the vLLM command line. The API key is never part
// of it: it is passed as VLLM_API_KEY in the container environment (see
// vllmAPIKeyEnv) so it doesn't show up in host `ps` output.
func buildVLLMServeArgs(spec LaunchSpec) []string {
	cmd := []string{
		"--model", spec.Model,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(spec.Port),
		"--gpu-memory-utilization", spec.MemUtil,
	}
	if spec.EnablePrefixCaching {
		cmd = append(cmd, "--enable-prefix-caching")
	} else {
		cmd = append(cmd, "--no-enable-prefix-caching")
	}
	if spec.ParallelismMode == ParallelismPipeline {
		cmd = append(cmd, "--pipeline-parallel-size", strconv.Itoa(spec.GPUs))
	} else {
		cmd = append(cmd, "--tensor-parallel-size", strconv.Itoa(spec.GPUs))
	}
	if spec.MaxLen != "" {
		cmd = append(cmd, "--max-model-len", spec.MaxLen)
	}
	if spec.ServedModelName != "" {
		cmd = append(cmd, "--served-model-name", spec.ServedModelName)
	}
	if spec.MaxNumSeqs != "" {
		cmd = append(cmd, "--max-num-seqs", spec.MaxNumSeqs)
	}
	if spec.CPUOffloadGB != "" && spec.CPUOffloadGB != "0" {
		cmd = append(cmd, "--cpu-offload-gb", spec.CPUOffloadGB)
	}
	if spec.DType != "" && spec.DType != "auto" {
		cmd = append(cmd, "--dtype", spec.DType)
	}
	if spec.KVCacheDType != "" && spec.KVCacheDType != "auto" {
		cmd = append(cmd, "--kv-cache-dtype", spec.KVCacheDType)
	}
	if spec.ToolParser != "" {
		cmd = append(cmd, "--tool-call-parser", spec.ToolParser, "--enable-auto-tool-choice")
	}
	if spec.TokenizerMode != "" && spec.TokenizerMode != "auto" {
		cmd = append(cmd, "--tokenizer-mode", spec.TokenizerMode)
	}
	if spec.ReasoningParser != "" {
		cmd = append(cmd, "--reasoning-parser", spec.ReasoningParser)
	}
	if spec.TrustRemoteCode {
		cmd = append(cmd, "--trust-remote-code")
	}
	if spec.BlockSize != "" {
		cmd = append(cmd, "--block-size", spec.BlockSize)
	}
	if spec.MoeBackend != "" && spec.MoeBackend != "auto" {
		cmd = append(cmd, "--moe-backend", spec.MoeBackend)
	}
	if spec.ExpertParallel {
		cmd = append(cmd, "--enable-expert-parallel")
	}
	if spec.DisableFlashInferAutotune {
		cmd = append(cmd, "--no-enable-flashinfer-autotune")
	}
	if spec.SpeculativeConfig != "" {
		cmd = append(cmd, "--speculative-config", spec.SpeculativeConfig)
	}
	cmd = append(cmd, spec.ExtraVLLMArgs...)
	return cmd
}

// vllmAPIKeyEnvName is read by vLLM's OpenAI server when --api-key is absent
// (vllm/entrypoints/openai/api_server.py, v0.23.0).
const vllmAPIKeyEnvName = "VLLM_API_KEY" //nolint:gosec // G101: an env var name, not a credential

// vllmAPIKeyEnv returns the container env entry carrying the API key, or nil.
func vllmAPIKeyEnv(apiKey string) []string {
	if apiKey == "" {
		return nil
	}
	return []string{vllmAPIKeyEnvName + "=" + apiKey}
}

// apiKeyFromContainer recovers a server container's API key: from
// VLLM_API_KEY in its env, or from --api-key in its command for containers
// created by older versions.
func apiKeyFromContainer(env []string, args []string) string {
	for _, entry := range env {
		if value, ok := strings.CutPrefix(entry, vllmAPIKeyEnvName+"="); ok && value != "" {
			return value
		}
	}
	for i := 0; i < len(args); i++ {
		if args[i] == "--api-key" && i+1 < len(args) {
			return args[i+1]
		}
		if value, ok := strings.CutPrefix(args[i], "--api-key="); ok {
			return value
		}
	}
	return ""
}

func normalizeTokenizerMode(mode string) (string, error) {
	mode = strings.TrimSpace(strings.ToLower(mode))
	if mode == "" {
		return "auto", nil
	}
	for _, option := range tokenizerModeOptions {
		if mode == option {
			return mode, nil
		}
	}
	return "", validationError("unsupported tokenizer mode %q; allowed: %s", mode, strings.Join(tokenizerModeOptions, ", "))
}

func normalizeReasoningParser(parser string) (string, error) {
	parser = strings.TrimSpace(parser)
	if parser == "" {
		return "", nil
	}
	if _, ok := allowedReasoningParsers[parser]; !ok {
		allowed := allowedReasoningParserNames()
		return "", validationError("unsupported reasoning parser %q; allowed: %s", parser, strings.Join(allowed, ", "))
	}
	return parser, nil
}

func normalizeBlockSize(blockSize string) (string, error) {
	blockSize = strings.TrimSpace(blockSize)
	if blockSize == "" {
		return "", nil
	}
	value, err := strconv.Atoi(blockSize)
	if err != nil || value < 16 {
		return "", validationError("block size must be a power of 2 and at least 16")
	}
	if value&(value-1) != 0 {
		return "", validationError("block size must be a power of 2")
	}
	return strconv.Itoa(value), nil
}

func normalizeMoeBackend(backend string) (string, error) {
	backend = strings.TrimSpace(strings.ToLower(backend))
	if backend == "" {
		return "auto", nil
	}
	for _, option := range moeBackendOptions {
		if backend == option {
			return backend, nil
		}
	}
	return "", validationError("unsupported MoE backend %q; allowed: %s", backend, strings.Join(moeBackendOptions, ", "))
}

func normalizeSpeculativeConfig(config string) (string, error) {
	config = strings.TrimSpace(config)
	if config == "" {
		return "", nil
	}
	if !json.Valid([]byte(config)) {
		return "", validationError("speculative config must be valid JSON")
	}
	var compacted bytes.Buffer
	if err := json.Compact(&compacted, []byte(config)); err != nil {
		return "", validationError("speculative config must be valid JSON")
	}
	return compacted.String(), nil
}

// normalizeModelKey lowercases the user-visible model identifier and
// validates it against a conservative character class. It is used as the key
// for routing table lookups so case-different labels do not produce
// duplicate entries. It returns "" for invalid input; callers should treat
// that as a validation error.
func normalizeModelKey(model string) string {
	model = strings.TrimSpace(strings.ToLower(model))
	if model == "" || len(model) > 128 {
		return ""
	}
	for i, r := range model {
		switch {
		case r >= 'a' && r <= 'z':
		case r >= '0' && r <= '9':
		case r == '.' || r == '_' || r == '-' || r == '/':
		default:
			return ""
		}
		if i == 0 && (r == '.' || r == '_' || r == '-' || r == '/') {
			return ""
		}
	}
	return model
}

// NormalizeModelKey validates and canonicalizes a user-supplied model routing
// key.
func NormalizeModelKey(model string) string {
	return normalizeModelKey(model)
}

// NormalizeModelKeyForMatch is a looser, internal matcher used for comparing
// against values already stored in Docker labels. It lowercases and trims the
// input and returns "" for empty results, but it does NOT enforce the strict
// character class — labels written by older versions may contain characters
// we no longer accept on input, and we still want to match them.
func NormalizeModelKeyForMatch(model string) string {
	model = strings.TrimSpace(strings.ToLower(model))
	if model == "" {
		return ""
	}
	return model
}

func StartModel(cfg LaunchConfig) error {
	hfCache := NormalizeHFHome(cfg.HFCache)
	if hfCache == "" {
		return validationError("hugging face cache directory is required")
	}
	vllmAPIKey := strings.TrimSpace(cfg.VLLMAPIKey)
	if strings.IndexFunc(vllmAPIKey, unicode.IsSpace) >= 0 {
		return validationError("vLLM API key cannot contain whitespace")
	}
	// serverAPIKey is the optional per-container override. The caller is
	// expected to set either the global vllmAPIKey or a per-server key,
	// but never both. We forward whichever is set as `--api-key` so vLLM
	// applies the more specific secret.
	serverAPIKey := strings.TrimSpace(cfg.ServerAPIKey)
	if strings.IndexFunc(serverAPIKey, unicode.IsSpace) >= 0 {
		return validationError("per-server API key cannot contain whitespace")
	}
	if vllmAPIKey != "" && serverAPIKey != "" {
		return validationError("vLLM API key and per-server API key are mutually exclusive; pass at most one")
	}
	effectiveAPIKey := vllmAPIKey
	if serverAPIKey != "" {
		effectiveAPIKey = serverAPIKey
	}
	model := strings.TrimSpace(cfg.Model)
	servedModelName := strings.TrimSpace(cfg.ServedModelName)
	port := cfg.Port
	gpus := cfg.GPUs
	gpuIds := cfg.GPUIDs
	memUtil := cfg.MemUtil
	maxLen := cfg.MaxLen
	maxNumSeqs := cfg.MaxNumSeqs
	cpuOffloadGB := cfg.CPUOffloadGB
	dtype := cfg.DType
	parallelismMode := cfg.ParallelismMode
	kvCacheDType := cfg.KVCacheDType
	toolParser := cfg.ToolParser
	tokenizerMode := cfg.TokenizerMode
	reasoningParser := cfg.ReasoningParser
	trustRemoteCode := cfg.TrustRemoteCode
	enablePrefixCaching := cfg.EnablePrefixCaching
	blockSize := cfg.BlockSize
	moeBackend := cfg.MoeBackend
	enableExpertParallel := cfg.ExpertParallel
	disableFlashInferAutotune := cfg.DisableFlashInferAutotune
	speculativeConfig := cfg.SpeculativeConfig
	hfToken := cfg.HFToken
	enableCUDACompatibility := cfg.EnableCUDACompatibility
	hfHubOffline := cfg.HFHubOffline
	hostBindIP := cfg.HostBindIP
	containerExposure := cfg.ContainerExposure
	extraVLLMArgs := cfg.ExtraVLLMArgs
	if model == "" {
		return validationError("model is required")
	}
	if port < 1 || port > 65535 {
		return validationError("port must be between 1 and 65535")
	}
	if gpus < 1 {
		return validationError("must specify at least 1 GPU")
	}
	parallelismMode, err := normalizeParallelismMode(parallelismMode, gpus)
	if err != nil {
		return err
	}
	if enableExpertParallel && (gpus < 2 || parallelismMode != ParallelismTensor) {
		return validationError("expert parallelism requires at least 2 GPUs in tensor parallelism mode")
	}
	moeBackend, err = normalizeMoeBackend(moeBackend)
	if err != nil {
		return err
	}
	if moeBackend != "auto" && !enableExpertParallel {
		return validationError("a non-default MoE backend requires expert parallelism")
	}
	hostBindAddr, err := normalizeHostBindIP(hostBindIP)
	if err != nil {
		return err
	}
	containerExposure, err = normalizeContainerExposure(containerExposure)
	if err != nil {
		return err
	}

	// Pull the image (which can take many minutes) before taking launchMu,
	// so a slow pull neither blocks other launches nor eats the container
	// start timeout.
	if err := ensureVLLMImageFn(); err != nil {
		return fmt.Errorf("failed to ensure vLLM image %s: %v", VLLMImage, err)
	}

	launchMu.Lock()
	defer launchMu.Unlock()

	// Single docker snapshot reused for the download-in-progress, GPU overlap,
	// and name-conflict checks below instead of three separate enumerations.
	snapshot, err := snapshotManagedContainersFn()
	if err != nil {
		return fmt.Errorf("failed to inspect existing containers before starting model: %v", err)
	}

	if downloadName := downloadContainerForModel(snapshot, model); downloadName != "" {
		return validationError("cannot start %s because it is currently being downloaded by %s", model, downloadName)
	}

	// Compute the container name up front so we can reject the request before
	// doing a net.Listen probe when a stale (stopped or running) container
	// already owns this name/port. Without this guard the user sees a
	// generic "container already exists" error only after the listener check
	// passes for a stopped container, which is confusing.
	shortName := model
	if idx := strings.LastIndex(model, "/"); idx != -1 {
		shortName = model[idx+1:]
	}
	shortName = SanitizeDockerNamePart(shortName)
	containerName := fmt.Sprintf("vllm-%s-%d", shortName, port)

	// Reject if any managed vLLM container (stopped or running) already
	// claims the target port via its name suffix. We use the suffix because
	// the port alone could be reused by a foreign process — the user
	// explicitly reserved `-<port>` for vllm-manager containers, and a
	// stale one would collide on the next start.
	portSuffix := fmt.Sprintf("-%d", port)
	for _, vc := range snapshot {
		if vc.name == containerName {
			return validationError("port %d is reserved by existing container %q (%s); remove it first or pick a different port", port, vc.name, vc.state)
		}
		if strings.HasSuffix(vc.name, portSuffix) && vc.name != containerName {
			return validationError("port %d is reserved by existing container %q (%s) with a different model name; remove it first or pick a different port", port, vc.name, vc.state)
		}
	}

	utilization, err := parseGPUMemoryUtilization(memUtil)
	if err != nil {
		return err
	}
	memUtil = strconv.FormatFloat(utilization, 'f', -1, 64)

	if _, err := parseMaxModelLen(maxLen); err != nil {
		return err
	}

	if _, err := parseMaxNumSeqs(maxNumSeqs); err != nil {
		return err
	}

	cpuOffloadGBValue, err := normalizeCPUOffloadGB(cpuOffloadGB)
	if err != nil {
		return err
	}
	cpuOffloadGB = strconv.Itoa(cpuOffloadGBValue)

	dtype, err = normalizeDType(dtype)
	if err != nil {
		return err
	}

	kvCacheDType, err = normalizeKVCacheDType(kvCacheDType)
	if err != nil {
		return err
	}

	if toolParser != "" {
		if _, ok := allowedToolParsers[toolParser]; !ok {
			allowed := allowedToolParserNames()
			return validationError("unsupported tool parser %q; allowed: %s", toolParser, strings.Join(allowed, ", "))
		}
	}
	tokenizerMode, err = normalizeTokenizerMode(tokenizerMode)
	if err != nil {
		return err
	}
	reasoningParser, err = normalizeReasoningParser(reasoningParser)
	if err != nil {
		return err
	}
	blockSize, err = normalizeBlockSize(blockSize)
	if err != nil {
		return err
	}
	speculativeConfig, err = normalizeSpeculativeConfig(speculativeConfig)
	if err != nil {
		return err
	}
	extraVLLMArgs, err = NormalizeExtraVLLMArgs(extraVLLMArgs)
	if err != nil {
		return err
	}
	if blockSize != "" && extraVLLMArgsContainFlag(extraVLLMArgs, "--block-size") {
		return validationError("block size was provided both as a legacy field and in extra vLLM args")
	}

	// Check if port is already in use and hold the listener until the container
	// is created.  This eliminates the TOCTOU window where another process could
	// bind the port between the listen check and ContainerCreate.  If container
	// creation fails the listener is closed and the port is released; if it
	// succeeds the listener is closed after the container is started (the
	// container's own port binding takes over).
	l, err := net.Listen("tcp", HostPort(hostBindAddr.String(), port))
	if err != nil {
		return validationError("port %d is already in use", port)
	}
	listenerOpen := true
	closeReservedPort := func() {
		if listenerOpen {
			_ = l.Close()
			listenerOpen = false
		}
	}
	defer closeReservedPort()

	gpuFlag, selectedGPUs, err := validateGPUSelection(gpus, gpuIds)
	if err != nil {
		return err
	}
	effectiveGPUIDs := make([]string, 0, len(selectedGPUs))
	for _, gpu := range selectedGPUs {
		effectiveGPUIDs = append(effectiveGPUIDs, strconv.Itoa(gpu.ID))
	}
	effectiveGPUIDsValue := strings.Join(effectiveGPUIDs, ",")

	if err := validateCPUOffloadRAM(cpuOffloadGBValue, len(selectedGPUs), GetSystemRAM()); err != nil {
		return err
	}

	// Reject if combined mem_util on any requested GPU would exceed 1.0
	totalGPUCount := len(selectedGPUs)
	var requestedGPUIDs []int
	if gpuIds != "" && gpuIds != "all" {
		for _, part := range strings.Split(gpuIds, ",") {
			if id, err := strconv.Atoi(strings.TrimSpace(part)); err == nil {
				requestedGPUIDs = append(requestedGPUIDs, id)
			}
		}
	}
	// selectedGPUs is always an explicit list, so derive IDs from it
	// when gpuIds was "all" — requestedGPUIDs will be empty in that case.
	if len(requestedGPUIDs) == 0 && len(selectedGPUs) > 0 {
		for _, g := range selectedGPUs {
			requestedGPUIDs = append(requestedGPUIDs, g.ID)
		}
	}
	if err := checkGPUOverlap(activeModelsFromContainers(snapshot), requestedGPUIDs, totalGPUCount, utilization); err != nil {
		return err
	}

	if warning, err := CheckModelQuantizationCompatibility(model, hfCache, LazyHFInfo(model, hfToken), selectedGPUs); err != nil {
		return err
	} else if warning != "" {
		logDockerMessage("WARNING: %s", warning)
	}

	if err := CheckModelFitsInVRAM(model, hfCache, selectedGPUs, gpus, parallelismMode, memUtil, maxLen, kvCacheDType, cpuOffloadGBValue); err != nil {
		return err
	}

	// The container-name / port-suffix collision check moved earlier in
	// StartModel so the user gets a clear "reserved by existing container"
	// error before we even probe the listener.

	launchSpec := LaunchSpec{
		Model:                     model,
		ServedModelName:           servedModelName,
		Port:                      port,
		GPUs:                      gpus,
		GPUIDs:                    effectiveGPUIDsValue,
		MemUtil:                   memUtil,
		MaxLen:                    maxLen,
		MaxNumSeqs:                maxNumSeqs,
		CPUOffloadGB:              cpuOffloadGB,
		DType:                     dtype,
		ParallelismMode:           parallelismMode,
		KVCacheDType:              kvCacheDType,
		ToolParser:                toolParser,
		TokenizerMode:             tokenizerMode,
		ReasoningParser:           reasoningParser,
		TrustRemoteCode:           trustRemoteCode,
		EnablePrefixCaching:       enablePrefixCaching,
		BlockSize:                 blockSize,
		MoeBackend:                moeBackend,
		ExpertParallel:            enableExpertParallel,
		DisableFlashInferAutotune: disableFlashInferAutotune,
		SpeculativeConfig:         speculativeConfig,
		BindIP:                    hostBindAddr.String(),
		ExtraVLLMArgs:             append([]string(nil), extraVLLMArgs...),
	}
	labels, err := serverContainerLabels(model, containerExposure, launchSpec)
	if err != nil {
		return err
	}

	return startManagedServerFn(startManagedServerArgs{
		containerName:           containerName,
		labels:                  labels,
		launchSpec:              launchSpec,
		hfCache:                 hfCache,
		hfToken:                 hfToken,
		enableCUDACompatibility: enableCUDACompatibility,
		hfHubOffline:            hfHubOffline,
		effectiveAPIKey:         effectiveAPIKey,
		port:                    port,
		hostBindAddr:            hostBindAddr,
		gpuFlag:                 gpuFlag,
		cpuOffloadGBValue:       cpuOffloadGBValue,
		closeReservedPort:       closeReservedPort,
	})
}

// serverShmSizeBytes sizes /dev/shm for serving containers instead of
// sharing the host IPC namespace. vLLM's multi-GPU docs use --shm-size=16G.
const serverShmSizeBytes = 16 << 30

// serverCacheBind mounts the HF cache read-only when HF_HUB_OFFLINE is set:
// with every file cached, vLLM (v0.23.0) and huggingface_hub only read it
// (the weight-loading file lock goes to the temp dir). Online, vLLM may
// download missing files at start, so the mount stays read-write.
func serverCacheBind(hfCache string, hfHubOffline bool) string {
	if hfHubOffline {
		return fmt.Sprintf("%s:/hf_cache:ro", hfCache)
	}
	return fmt.Sprintf("%s:/hf_cache", hfCache)
}

// serverContainerEnv is the environment for a serving container. With a
// read-only cache, transformers' dynamic-module cache (used by
// trust_remote_code models, default $HF_HOME/modules) moves to /tmp.
func serverContainerEnv(args startManagedServerArgs) []string {
	env := []string{"HF_HOME=/hf_cache"}
	if args.hfHubOffline {
		env = append(env, "HF_MODULES_CACHE=/tmp/hf_modules")
	}
	if args.hfToken != "" {
		env = append(env, fmt.Sprintf("HF_TOKEN=%s", args.hfToken))
	}
	if args.enableCUDACompatibility {
		env = append(env, "VLLM_ENABLE_CUDA_COMPATIBILITY=1")
	}
	if args.hfHubOffline {
		env = append(env, "HF_HUB_OFFLINE=1")
	}
	return append(env, vllmAPIKeyEnv(args.effectiveAPIKey)...)
}

// imagePullTimeout bounds a vLLM image pull, which runs outside launchMu.
const imagePullTimeout = 30 * time.Minute

// ensureVLLMImageFn pulls the configured vLLM image if it isn't local. A
// package var so tests can stub it.
var ensureVLLMImageFn = func() error {
	return withDockerClient(imagePullTimeout, func(ctx context.Context, cli *dockerclient.Client) error {
		return ensureDockerImage(ctx, cli, VLLMImage)
	})
}

// requireLocalImage fails fast when the image isn't present; under launchMu
// the image must already have been pulled by ensureVLLMImageFn.
func requireLocalImage(ctx context.Context, cli *dockerclient.Client, imageName string) error {
	logDockerAPI("image inspect", imageName)
	if _, err := cli.ImageInspect(ctx, imageName); err != nil {
		if cerrdefs.IsNotFound(err) {
			return fmt.Errorf("image %s is not available locally; it must be pulled before launch", imageName)
		}
		return err
	}
	return nil
}

func startManagedServerContainer(args startManagedServerArgs) error {
	env := serverContainerEnv(args)

	cmd := buildVLLMServeArgs(args.launchSpec)

	return withDockerClient(execTimeoutStart, func(ctx context.Context, cli *dockerclient.Client) error {
		if err := requireLocalImage(ctx, cli, VLLMImage); err != nil {
			return err
		}

		portStr := strconv.Itoa(args.port)
		ulimits := cpuOffloadUlimits(args.cpuOffloadGBValue)
		logArgs := []string{
			args.containerName,
			"image=" + VLLMImage,
			"shm-size=16g",
			"runtime=nvidia",
			"gpus=" + args.gpuFlag,
			"ports=" + args.hostBindAddr.String() + ":" + portStr + ":" + portStr,
			"network=bridge",
			"bind=" + serverCacheBind(args.hfCache, args.hfHubOffline),
			"cmd=" + strings.Join(cmd, " "),
		}
		if len(ulimits) > 0 {
			logArgs = append(logArgs, "ulimit=memlock=-1:-1")
		}
		logDockerAPI(
			"container create",
			logArgs...,
		)
		p, _ := network.ParsePort(portStr + "/tcp")
		portBinding := network.PortMap{
			p: []network.PortBinding{
				{
					HostIP:   args.hostBindAddr,
					HostPort: portStr,
				},
			},
		}
		exposedPorts := network.PortSet{
			p: struct{}{},
		}
		networkMode := container.NetworkMode("bridge")

		created, err := cli.ContainerCreate(ctx, dockerclient.ContainerCreateOptions{
			Name: args.containerName,
			Config: &container.Config{
				Image:        VLLMImage,
				Cmd:          cmd,
				Env:          env,
				Labels:       args.labels,
				ExposedPorts: exposedPorts,
			},
			HostConfig: &container.HostConfig{
				ShmSize:      serverShmSizeBytes,
				Runtime:      "nvidia",
				NetworkMode:  networkMode,
				PortBindings: portBinding,
				Binds:        []string{serverCacheBind(args.hfCache, args.hfHubOffline)},
				Resources: container.Resources{
					DeviceRequests: []container.DeviceRequest{dockerDeviceRequest(args.gpuFlag)},
					Ulimits:        ulimits,
				},
			},
		})
		if err != nil {
			return err
		}
		args.closeReservedPort()

		logDockerAPI("container start", created.ID)
		if _, err := cli.ContainerStart(ctx, created.ID, dockerclient.ContainerStartOptions{}); err != nil {
			logDockerAPI("container remove", created.ID, "force=true")
			if _, removeErr := cli.ContainerRemove(context.Background(), created.ID, dockerclient.ContainerRemoveOptions{Force: true}); removeErr != nil {
				return fmt.Errorf("failed to start container %s: %v (cleanup failed: %v)", created.ID, err, removeErr)
			}
			return fmt.Errorf("failed to start container %s: %v", created.ID, err)
		}
		return nil
	})
}

func StopModel(port int) error {
	suffix := fmt.Sprintf("-%d", port)
	stopped := false
	err := withDockerClient(execTimeoutLong, func(ctx context.Context, cli *dockerclient.Client) error {
		containers, err := listContainers(ctx, cli)
		if err != nil {
			return err
		}
		for _, item := range containers {
			name := dockerContainerName(item)
			if strings.HasPrefix(name, "vllm-") && strings.HasSuffix(name, suffix) {
				metadata, err := inspectContainer(ctx, cli, item.ID)
				if err != nil {
					return fmt.Errorf("failed to inspect container %s: %v", item.ID, err)
				}
				if !isManagedServerContainer(containerLabels(metadata)) {
					continue
				}
				logDockerAPI("container stop", name)
				if _, err := cli.ContainerStop(ctx, item.ID, dockerclient.ContainerStopOptions{}); err != nil {
					return err
				}
				stopped = true
				return nil
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	if stopped {
		return nil
	}
	return validationError("no vLLM server found on port %d", port)
}

func RemoveModel(containerID string) error {
	containerID = strings.TrimSpace(containerID)
	if containerID == "" {
		return validationError("container id is required")
	}

	return withDockerClient(execTimeoutShort, func(ctx context.Context, cli *dockerclient.Client) error {
		metadata, err := inspectContainer(ctx, cli, containerID)
		if err != nil {
			return fmt.Errorf("failed to inspect container %s: %v", containerID, err)
		}
		if !isManagedContainer(containerLabels(metadata)) {
			return validationError("container %s is not managed by vllm-manager", containerID)
		}
		if metadata.State != nil && (metadata.State.Running || metadata.State.Paused || metadata.State.Restarting) {
			status := string(metadata.State.Status)
			if status == "" {
				status = "active"
			}
			return validationError("container %s is %s; stop it before removing", containerID, status)
		}

		logDockerAPI("container remove", containerID, "force=false")
		if _, err := cli.ContainerRemove(ctx, containerID, dockerclient.ContainerRemoveOptions{}); err != nil {
			return fmt.Errorf("failed to remove container %s: %v", containerID, err)
		}
		return nil
	})
}

// RestartModel restarts a managed container. Restarting a server container
// re-acquires its GPUs, so it takes the global launch mutex and runs the same
// GPU overlap preflight as StartModel against the other running containers
// (the container's own allocation never counts against itself). A stopped
// container additionally gets the VRAM fit check using its recorded launch
// parameters; a running one skips it because its own allocation is still
// reflected in the GPUs' free memory.
func RestartModel(containerID string) error {
	containerID = strings.TrimSpace(strings.TrimPrefix(containerID, "/"))
	if containerID == "" {
		return validationError("container id is required")
	}

	launchMu.Lock()
	defer launchMu.Unlock()

	snapshot, err := snapshotManagedContainersFn()
	if err != nil {
		return fmt.Errorf("failed to inspect existing containers before restarting %s: %v", containerID, err)
	}
	target, ok, err := findManagedContainer(snapshot, containerID)
	if err != nil {
		return err
	}
	if !ok {
		return validationError("container %s is not managed by vllm-manager", containerID)
	}
	if err := checkRestartGPUAvailability(snapshot, target); err != nil {
		return err
	}
	return restartContainerFn(target.id)
}

// checkRestartGPUAvailability applies StartModel's GPU preflight to an
// existing server container using the parameters it was launched with.
// Download containers hold no GPUs and pass trivially.
func checkRestartGPUAvailability(snapshot []managedVLLMContainer, target managedVLLMContainer) error {
	model, ok := buildActiveModel(target)
	if !ok {
		return nil
	}

	others := make([]managedVLLMContainer, 0, len(snapshot))
	for _, vc := range snapshot {
		if vc.id != target.id {
			others = append(others, vc)
		}
	}

	totalGPUs := 0
	if model.GPUIDs == "all" || model.GPUIDs == "" {
		if tp, err := strconv.Atoi(model.GPUs); err != nil || tp <= 0 {
			gpuList, err := RequireDetectedGPUs()
			if err != nil {
				return err
			}
			totalGPUs = len(gpuList)
		}
	}
	gpuIDs := activeModelGPUIDs(model, totalGPUs)

	memUtil := model.MemUtil
	if _, err := parseGPUMemoryUtilization(memUtil); err != nil {
		// Legacy containers without a recorded value run with vLLM's default.
		memUtil = ""
	}
	utilization, err := parseGPUMemoryUtilization(memUtil)
	if err != nil {
		return err
	}

	if err := checkGPUOverlap(activeModelsFromContainers(others), gpuIDs, len(gpuIDs), utilization); err != nil {
		return err
	}

	if strings.EqualFold(target.state, "running") {
		return nil
	}
	return checkRestartVRAMFit(target, model, gpuIDs, memUtil)
}

// checkRestartVRAMFit runs CheckModelFitsInVRAM for a stopped container when
// its Hugging Face cache mount and model files are still present. When they
// are not, the check cannot be computed and the restart proceeds as before.
func checkRestartVRAMFit(target managedVLLMContainer, model ActiveModel, gpuIDs []int, memUtil string) error {
	hfCache := hfCacheFromContainer(target)
	if hfCache == "" || len(gpuIDs) == 0 {
		return nil
	}
	if _, err := os.Stat(modelCacheDir(hfCache, model.Model)); err != nil {
		return nil
	}

	ids := make([]string, len(gpuIDs))
	for i, id := range gpuIDs {
		ids[i] = strconv.Itoa(id)
	}
	_, selectedGPUs, err := validateGPUSelection(len(gpuIDs), strings.Join(ids, ","))
	if err != nil {
		return err
	}

	maxLen := model.MaxLen
	if maxLen == "default" {
		maxLen = ""
	}
	cpuOffloadGB, err := normalizeCPUOffloadGB(model.CPUOffloadGB)
	if err != nil {
		cpuOffloadGB = 0
	}
	return CheckModelFitsInVRAM(model.Model, hfCache, selectedGPUs, len(selectedGPUs), model.ParallelismMode, memUtil, maxLen, model.KVCacheDType, cpuOffloadGB)
}

// hfCacheFromContainer returns the host Hugging Face cache path bound to
// /hf_cache by startManagedServerContainer, or "" when absent.
func hfCacheFromContainer(vc managedVLLMContainer) string {
	if vc.metadata.HostConfig == nil {
		return ""
	}
	for _, bind := range vc.metadata.HostConfig.Binds {
		if host, ok := strings.CutSuffix(bind, ":/hf_cache"); ok {
			return host
		}
	}
	return ""
}

func restartManagedContainer(containerID string) error {
	return withDockerClient(execTimeoutLong, func(ctx context.Context, cli *dockerclient.Client) error {
		timeout := int(execTimeoutLong.Seconds())
		logDockerAPI("container restart", containerID)
		if _, err := cli.ContainerRestart(ctx, containerID, dockerclient.ContainerRestartOptions{Timeout: &timeout}); err != nil {
			return fmt.Errorf("failed to restart container %s: %v", containerID, err)
		}
		return nil
	})
}
