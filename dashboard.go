package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"vllm-manager/api"
)

const dashboardShutdownTimeout = 10 * time.Second

type dashboardOptions struct {
	Host         string
	Port         string
	HTTPSEnabled bool
	ProxyEnabled bool
	// InsecureNoAuth allows a non-loopback bind without a dashboard password.
	InsecureNoAuth bool
	Monitoring     monitoringOptions
}

type startModelRequest struct {
	Model                     string   `json:"model"`
	ServedModelName           string   `json:"served_model_name"`
	Port                      int      `json:"port"`
	GPUs                      int      `json:"gpus"`
	GPUIDs                    string   `json:"gpu_ids"`
	MemUtil                   string   `json:"mem_util"`
	MaxLen                    string   `json:"max_len"`
	MaxNumSeqs                string   `json:"max_num_seqs"`
	CPUOffloadGB              string   `json:"cpu_offload_gb"`
	DType                     string   `json:"dtype"`
	ParallelismMode           string   `json:"parallelism_mode"`
	KVCacheDType              string   `json:"kv_cache_dtype"`
	ToolParser                string   `json:"tool_parser"`
	TokenizerMode             string   `json:"tokenizer_mode"`
	ReasoningParser           string   `json:"reasoning_parser"`
	TrustRemoteCode           bool     `json:"trust_remote_code"`
	EnablePrefixCaching       *bool    `json:"enable_prefix_caching"`
	BlockSize                 string   `json:"block_size"`
	MoeBackend                string   `json:"moe_backend"`
	ExpertParallel            bool     `json:"enable_expert_parallel"`
	DisableFlashInferAutotune bool     `json:"disable_flashinfer_autotune"`
	SpeculativeConfig         string   `json:"speculative_config"`
	BindIP                    string   `json:"bind_ip"`
	UseAPIKey                 bool     `json:"use_api_key"`
	ServerAPIKey              string   `json:"server_api_key"`
	ExtraVLLMArgs             []string `json:"extra_vllm_args"`
}

func newDashboardMuxWithOptions(opts dashboardOptions) (*http.ServeMux, *dashboardAuth) {
	mux := http.NewServeMux()
	auth := newDashboardAuth()
	authHandler := func(next http.HandlerFunc) http.HandlerFunc {
		handler := corsMiddleware(next)
		return func(w http.ResponseWriter, r *http.Request) {
			// Without a password, refuse Host names a rebound DNS entry
			// could use (see isAllowedHost).
			if !auth.required() && !isAllowedHost(r.Host) {
				writeJSONError(w, http.StatusForbidden, "host not allowed; set VLLM_MANAGER_PASSWORD or add it to VLLM_MANAGER_ALLOWED_HOSTS")
				return
			}
			handler(w, r)
		}
	}
	apiHandler := func(next http.HandlerFunc) http.HandlerFunc {
		return authHandler(auth.require(next))
	}

	mux.HandleFunc("/api/auth/status", authHandler(auth.statusHandler))
	mux.HandleFunc("/api/auth/login", authHandler(auth.loginHandler))
	mux.HandleFunc("/api/auth/logout", authHandler(auth.logoutHandler))
	registerAPIRoutes(mux, apiHandler, opts)
	registerStaticRoutes(mux)

	// Proxy routes
	if opts.ProxyEnabled {
		mux.HandleFunc("/v1/", inferenceProxyHandler())
	}

	return mux, auth
}

func validateRoutingTableForActiveModels(table map[string]int, models []api.ActiveModel) (map[string]int, error) {
	liveByPort := make(map[int]string, len(models))
	for _, model := range models {
		port, ok := parseActiveModelPort(model)
		if !ok {
			continue
		}
		modelName := routingModelName(model.Model, model.ServedModelName)
		if modelName == "" {
			continue
		}
		if existing := liveByPort[port]; existing != "" {
			return nil, newAppError(http.StatusBadRequest, "multiple running managed models report port %d: %q and %q", port, existing, modelName)
		}
		liveByPort[port] = modelName
	}

	validated := make(map[string]int, len(table))
	seenModels := make(map[string]string, len(table))
	seenPorts := make(map[int]string, len(table))
	for rawModel, port := range table {
		modelName := strings.TrimSpace(rawModel)
		if api.NormalizeModelKey(modelName) == "" {
			return nil, newAppError(http.StatusBadRequest, "invalid model name %q", rawModel)
		}
		if port < 1 || port > 65535 {
			return nil, newAppError(http.StatusBadRequest, "port for %q must be between 1 and 65535", modelName)
		}
		modelKey := api.NormalizeModelKeyForMatch(modelName)
		if existing := seenModels[modelKey]; existing != "" {
			return nil, newAppError(http.StatusBadRequest, "duplicate route for model %q and %q", existing, modelName)
		}
		if existing := seenPorts[port]; existing != "" {
			return nil, newAppError(http.StatusBadRequest, "duplicate route port %d for %q and %q", port, existing, modelName)
		}
		liveModel, ok := liveByPort[port]
		if !ok {
			return nil, newAppError(http.StatusBadRequest, "port %d is not a running managed vLLM container", port)
		}
		if api.NormalizeModelKeyForMatch(liveModel) != modelKey {
			return nil, newAppError(http.StatusBadRequest, "route %q on port %d does not match running managed model %q", modelName, port, liveModel)
		}
		seenModels[modelKey] = modelName
		seenPorts[port] = modelName
		validated[modelName] = port
	}
	return validated, nil
}

func dashboardExposure(proxyEnabled bool) string {
	if proxyEnabled {
		return api.ContainerExposureProxy
	}
	return api.ContainerExposureDirect
}

func filterDashboardModels(models []api.ActiveModel, proxyEnabled bool) []api.ActiveModel {
	exposure := dashboardExposure(proxyEnabled)
	filtered := make([]api.ActiveModel, 0, len(models))
	for _, model := range models {
		if model.Exposure != exposure || model.LaunchSpec == nil {
			continue
		}
		filtered = append(filtered, model)
	}
	return filtered
}

func auditContainerDisplayName(containerID string, model api.ActiveModel) string {
	if strings.TrimSpace(model.ContainerName) != "" {
		return model.ContainerName
	}
	if strings.TrimSpace(containerID) != "" {
		return containerID
	}
	return "container"
}

func registerAPIRoutes(mux *http.ServeMux, apiHandler func(http.HandlerFunc) http.HandlerFunc, opts dashboardOptions) {
	proxyEnabled := opts.ProxyEnabled
	mux.HandleFunc("/api/settings", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			status := getSettingsStatus()
			status.ProxyEnabled = proxyEnabled
			writeJSON(w, status)
			return
		}
		if r.Method == http.MethodPost {
			var req struct {
				HFCache                 string  `json:"hf_cache"`
				HFToken                 string  `json:"hf_token"`
				ClearHFToken            bool    `json:"clear_hf_token"`
				VLLMAPIKey              string  `json:"vllm_api_key"`
				ClearVLLMAPIKey         bool    `json:"clear_vllm_api_key"`
				InferenceAPIKey         string  `json:"inference_api_key"`
				ClearInferenceAPIKey    bool    `json:"clear_inference_api_key"`
				EnableCUDACompatibility *bool   `json:"enable_cuda_compatibility"`
				HFHubOffline            *bool   `json:"hf_hub_offline"`
				VLLMImage               *string `json:"vllm_image"`
				ServerBindIP            *string `json:"server_bind_ip"`
			}
			if !decodeJSONBody(w, r, &req) {
				return
			}

			saved, err := updateSettings(SettingsUpdate{
				HFCache:                 req.HFCache,
				HFToken:                 req.HFToken,
				ClearHFToken:            req.ClearHFToken,
				VLLMAPIKey:              req.VLLMAPIKey,
				ClearVLLMAPIKey:         req.ClearVLLMAPIKey,
				InferenceAPIKey:         req.InferenceAPIKey,
				ClearInferenceAPIKey:    req.ClearInferenceAPIKey,
				EnableCUDACompatibility: req.EnableCUDACompatibility,
				HFHubOffline:            req.HFHubOffline,
				VLLMImage:               req.VLLMImage,
				ServerBindIP:            req.ServerBindIP,
			})
			if err != nil {
				writeAPIError(w, err)
				return
			}
			// hf_cache is the normalized path that was saved, so the UI can
			// report it when it differs from what was entered.
			writeJSON(w, map[string]string{"status": "success", "hf_cache": saved.HFCache})
			return
		}
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
	}))

	mux.HandleFunc("/api/settings/vllm-api-key", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		writeJSON(w, map[string]string{"vllm_api_key": getSettings().VLLMAPIKey})
	}))

	mux.HandleFunc("/api/proxy-users", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			writeJSON(w, listProxyUsers())
			return
		}
		if r.Method == http.MethodPost {
			var req struct {
				Username string `json:"username"`
			}
			if !decodeJSONBody(w, r, &req) {
				return
			}
			user, err := createProxyUser(req.Username)
			if err != nil {
				writeAPIError(w, err)
				return
			}
			appendAuditEvent(auditEvent{
				Action:   "proxy_api_key_created",
				Result:   "success",
				Username: user.Username,
				Summary:  "Created proxy API key for " + user.Username,
			})
			writeJSON(w, map[string]interface{}{
				"username":      user.Username,
				"api_key":       user.APIKey,
				"request_count": user.RequestCount,
			})
			return
		}
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
	}))

	mux.HandleFunc("/api/proxy-users/key", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		key, err := revealProxyUserKey(r.URL.Query().Get("username"))
		if err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, map[string]string{"api_key": key})
	}))

	mux.HandleFunc("/api/proxy-users/revoke", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Username string `json:"username"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if err := revokeProxyUser(req.Username); err != nil {
			writeAPIError(w, err)
			return
		}
		appendAuditEvent(auditEvent{
			Action:   "proxy_api_key_deleted",
			Result:   "success",
			Username: strings.TrimSpace(req.Username),
			Summary:  "Revoked proxy API key for " + strings.TrimSpace(req.Username),
		})
		writeJSON(w, map[string]string{"status": "revoked"})
	}))

	mux.HandleFunc("/api/models/server-api-key", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		if proxyEnabled {
			writeJSONError(w, http.StatusNotFound, "per-server API keys are not exposed in proxy mode")
			return
		}
		containerName := strings.TrimSpace(r.URL.Query().Get("container_name"))
		if containerName == "" {
			writeJSONError(w, http.StatusBadRequest, "container_name is required")
			return
		}
		key := getSettings().ServerAPIKeys[containerName]
		if key == "" {
			writeJSONError(w, http.StatusNotFound, "no per-server API key configured for this container")
			return
		}
		writeJSON(w, map[string]string{"server_api_key": key})
	}))

	if proxyEnabled {
		mux.HandleFunc("/api/routing", apiHandler(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodGet {
				table := getSettings().RoutingTable
				if table == nil {
					table = make(map[string]int)
				}
				writeJSON(w, table)
				return
			}
			if r.Method == http.MethodPost {
				var table map[string]int
				if !decodeJSONBody(w, r, &table) {
					return
				}
				settings := getSettings()
				models, err := api.GetActiveModels(settings.VLLMAPIKey, settings.HFCache)
				if err != nil {
					writeAPIError(w, err)
					return
				}
				models = filterDashboardModels(models, true)
				validated, err := validateRoutingTableForActiveModels(table, models)
				if err != nil {
					writeAPIError(w, err)
					return
				}
				if err := replaceRoutingTable(validated); err != nil {
					writeAPIError(w, err)
					return
				}
				writeJSON(w, map[string]string{"status": "success"})
				return
			}
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		}))
	} else {
		mux.HandleFunc("/api/routing", apiHandler(func(w http.ResponseWriter, r *http.Request) {
			writeJSONError(w, http.StatusNotFound, "proxy gateway is disabled")
		}))
	}

	mux.HandleFunc("/api/config", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		config := api.LaunchDefaults()
		config.HFCache = getSettings().HFCache
		ram := api.GetSystemRAM()
		config.RAMTotal = ram.Total
		config.RAMFree = ram.Free
		config.GPUTopologyLinks, config.GPUTopologyError = api.GetGPUTopologyLinks()
		writeJSON(w, config)
	}))

	mux.HandleFunc("/api/audit-logs", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		events, err := readAuditEvents(parseAuditLimit(r.URL.Query().Get("limit")))
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("failed to read audit log: %v", err))
			return
		}
		writeJSON(w, events)
	}))

	mux.HandleFunc("/api/models/best-fit", apiHandler(bestFitHandler))

	mux.HandleFunc("/api/gpus", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		gpus, err := api.GetGPUInfo()
		if err != nil {
			writeJSONError(w, http.StatusServiceUnavailable, fmt.Sprintf("GPU detection failed: %v", err))
			return
		}
		writeJSON(w, gpus)
	}))

	mux.HandleFunc("/api/models/active", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		settings := getSettings()
		models, err := api.GetActiveModels(settings.VLLMAPIKey, settings.HFCache)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if models == nil {
			models = []api.ActiveModel{}
		}
		models = filterDashboardModels(models, proxyEnabled)
		// Enrich the response with per-server key status without exposing the
		// secret itself. A missing entry means the global key is in use.
		for i := range models {
			if proxyEnabled {
				scheme := "http"
				if opts.HTTPSEnabled {
					scheme = "https"
				}
				models[i].APIUrl = fmt.Sprintf("%s://%s/v1", scheme, r.Host)
			}
			_, hasKey := settings.ServerAPIKeys[models[i].ContainerName]
			models[i].HasServerAPIKey = hasKey
			if hasKey {
				models[i].APIKeyMode = "custom"
			} else if strings.TrimSpace(models[i].APIKey) != "" {
				models[i].APIKeyMode = "global"
			} else {
				models[i].APIKeyMode = "none"
			}
		}
		syncMonitoringTargets(opts.Monitoring)
		writeJSON(w, models)
	}))

	mux.HandleFunc("/api/models/downloaded", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		settings := getSettings()
		models, _ := api.GetDownloadedModels(settings.HFCache)
		if models == nil {
			models = []api.DownloadedModel{}
		}
		writeJSON(w, models)
	}))

	mux.HandleFunc("/api/models/start", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req startModelRequest
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if req.EnablePrefixCaching == nil {
			enabled := true
			req.EnablePrefixCaching = &enabled
		}

		log.Printf("[API] /api/models/start requested! Model=%s ServedModelName=%s Port=%d GPUs=%d GPUIDs=%s MemUtil=%s MaxLen=%s MaxNumSeqs=%s CPUOffloadGB=%s DType=%s ParallelismMode=%s KVCacheDType=%s Parser=%s TokenizerMode=%s ReasoningParser=%s TrustRemoteCode=%t EnablePrefixCaching=%t BlockSize=%s MoeBackend=%s ExpertParallel=%t DisableFlashInferAutotune=%t SpeculativeConfigSet=%t\n",
			req.Model, req.ServedModelName, req.Port, req.GPUs, req.GPUIDs, req.MemUtil, req.MaxLen, req.MaxNumSeqs, req.CPUOffloadGB, req.DType, req.ParallelismMode, req.KVCacheDType, req.ToolParser, req.TokenizerMode, req.ReasoningParser, req.TrustRemoteCode, *req.EnablePrefixCaching, req.BlockSize, req.MoeBackend, req.ExpertParallel, req.DisableFlashInferAutotune, strings.TrimSpace(req.SpeculativeConfig) != "")

		_, err := api.RequireDetectedGPUs()
		if err != nil {
			status := http.StatusServiceUnavailable
			if api.IsValidationError(err) {
				status = http.StatusBadRequest
			}
			writeJSONError(w, status, err.Error())
			return
		}

		settings := getSettings()
		hostBindIP := settings.ServerBindIP
		containerExposure := api.ContainerExposureDirect
		if proxyEnabled {
			hostBindIP = "127.0.0.1"
			containerExposure = api.ContainerExposureProxy
		} else if strings.TrimSpace(req.BindIP) != "" {
			hostBindIP = strings.TrimSpace(req.BindIP)
		}
		serverAPIKey := ""
		vllmAPIKey := ""
		if !proxyEnabled && req.UseAPIKey {
			serverAPIKey = strings.TrimSpace(req.ServerAPIKey)
			vllmAPIKey = settings.VLLMAPIKey
		}
		if serverAPIKey != "" {
			vllmAPIKey = ""
		}
		auditParams := auditLaunchParams(req, containerExposure, hostBindIP)
		if err := api.StartModel(api.LaunchConfig{
			Model:                     req.Model,
			ServedModelName:           req.ServedModelName,
			Port:                      req.Port,
			GPUs:                      req.GPUs,
			GPUIDs:                    req.GPUIDs,
			MemUtil:                   req.MemUtil,
			MaxLen:                    req.MaxLen,
			MaxNumSeqs:                req.MaxNumSeqs,
			CPUOffloadGB:              req.CPUOffloadGB,
			DType:                     req.DType,
			ParallelismMode:           req.ParallelismMode,
			KVCacheDType:              req.KVCacheDType,
			ToolParser:                req.ToolParser,
			TokenizerMode:             req.TokenizerMode,
			ReasoningParser:           req.ReasoningParser,
			TrustRemoteCode:           req.TrustRemoteCode,
			EnablePrefixCaching:       *req.EnablePrefixCaching,
			BlockSize:                 req.BlockSize,
			MoeBackend:                req.MoeBackend,
			ExpertParallel:            req.ExpertParallel,
			DisableFlashInferAutotune: req.DisableFlashInferAutotune,
			SpeculativeConfig:         req.SpeculativeConfig,
			HFCache:                   settings.HFCache,
			HFToken:                   settings.HFToken,
			VLLMAPIKey:                vllmAPIKey,
			EnableCUDACompatibility:   settings.EnableCUDACompatibility,
			HFHubOffline:              settings.HFHubOffline,
			HostBindIP:                hostBindIP,
			ContainerExposure:         containerExposure,
			ServerAPIKey:              serverAPIKey,
			ExtraVLLMArgs:             req.ExtraVLLMArgs,
		}); err != nil {
			appendAuditEvent(auditEvent{
				Action:  "model_deploy",
				Result:  "failed",
				Model:   req.Model,
				Port:    req.Port,
				Params:  auditParams,
				Error:   err.Error(),
				Summary: fmt.Sprintf("Failed to deploy %s on port %d", req.Model, req.Port),
			})
			writeAPIError(w, err)
			return
		}
		appendAuditEvent(auditEvent{
			Action:  "model_deploy",
			Result:  "success",
			Model:   req.Model,
			Port:    req.Port,
			Params:  auditParams,
			Summary: fmt.Sprintf("Deployed %s on port %d", req.Model, req.Port),
		})
		// Persist the per-server API key against the container name we just
		// created. The proxy and the per-server-key map both use this name
		// as a stable identifier, so the routing table alone is not enough.
		if serverAPIKey != "" {
			shortName := req.Model
			if idx := strings.LastIndex(req.Model, "/"); idx != -1 {
				shortName = req.Model[idx+1:]
			}
			shortName = api.SanitizeDockerNamePart(shortName)
			containerName := fmt.Sprintf("vllm-%s-%d", shortName, req.Port)
			upsertServerAPIKey(containerName, serverAPIKey)
			appendAuditEvent(auditEvent{
				Action:        "server_api_key_created",
				Result:        "success",
				ContainerName: containerName,
				Model:         req.Model,
				Port:          req.Port,
				Summary:       "Created per-server API key for " + containerName,
			})
		}
		upsertRoute(routingModelName(req.Model, req.ServedModelName), req.Port)
		syncMonitoringTargets(opts.Monitoring)
		writeJSON(w, map[string]string{"status": "success"})
	}))

	mux.HandleFunc("/api/models/import-command", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Command string `json:"command"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		parsed, err := api.ParseImportedCommand(req.Command)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, parsed)
	}))

	mux.HandleFunc("/api/models/stop", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Port int `json:"port"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if req.Port < 1 || req.Port > 65535 {
			writeJSONError(w, http.StatusBadRequest, "port must be between 1 and 65535")
			return
		}

		if err := api.StopModel(req.Port); err != nil {
			appendAuditEvent(auditEvent{
				Action:  "model_stop",
				Result:  "failed",
				Port:    req.Port,
				Error:   err.Error(),
				Summary: fmt.Sprintf("Failed to stop server on port %d", req.Port),
			})
			writeAPIError(w, err)
			return
		}
		removedKeys := cleanupModelStateForPort(req.Port)
		appendAuditEvent(auditEvent{
			Action:  "model_stop",
			Result:  "success",
			Port:    req.Port,
			Summary: fmt.Sprintf("Stopped server on port %d", req.Port),
		})
		auditedServerAPIKeyDeletes(removedKeys)
		syncMonitoringTargets(opts.Monitoring)
		writeJSON(w, map[string]string{"status": "stopped"})
	}))

	mux.HandleFunc("/api/models/remove", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			ContainerID string `json:"container_id"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if strings.TrimSpace(req.ContainerID) == "" {
			writeJSONError(w, http.StatusBadRequest, "container_id is required")
			return
		}

		modelState, cleanupState, cleanupErr := api.GetManagedModelByContainerID(req.ContainerID)
		if cleanupErr != nil {
			log.Printf("[API] warning: failed to resolve managed container %s for state cleanup: %v", req.ContainerID, cleanupErr)
		}
		containerDisplayName := auditContainerDisplayName(req.ContainerID, modelState)
		if err := api.RemoveModel(req.ContainerID); err != nil {
			appendAuditEvent(auditEvent{
				Action:      "model_remove",
				Result:      "failed",
				ContainerID: req.ContainerID,
				Error:       err.Error(),
				Summary:     "Failed to remove " + containerDisplayName,
			})
			writeAPIError(w, err)
			return
		}
		appendAuditEvent(auditEvent{
			Action:        "model_remove",
			Result:        "success",
			Model:         modelState.Model,
			ContainerID:   req.ContainerID,
			ContainerName: modelState.ContainerName,
			Summary:       "Removed " + containerDisplayName,
		})
		var removedKeys []string
		if cleanupState {
			removedKeys = cleanupModelStateForActiveModel(modelState)
		}
		auditedServerAPIKeyDeletes(removedKeys)
		syncMonitoringTargets(opts.Monitoring)
		writeJSON(w, map[string]string{"status": "removed"})
	}))

	mux.HandleFunc("/api/models/downloaded/delete", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Model string `json:"model"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if strings.TrimSpace(req.Model) == "" {
			writeJSONError(w, http.StatusBadRequest, "model is required")
			return
		}

		if err := api.DeleteDownloadedModel(req.Model, getSettings().HFCache); err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, map[string]string{"status": "deleted"})
	}))

	mux.HandleFunc("/api/models/restart", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			ContainerID string `json:"container_id"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if strings.TrimSpace(req.ContainerID) == "" {
			writeJSONError(w, http.StatusBadRequest, "container_id is required")
			return
		}

		model, ok, err := api.GetManagedModelByContainerID(req.ContainerID)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		if !ok || len(filterDashboardModels([]api.ActiveModel{model}, proxyEnabled)) == 0 {
			writeJSONError(w, http.StatusNotFound, "container is not available in the current dashboard mode")
			return
		}

		if err := api.RestartModel(req.ContainerID); err != nil {
			appendAuditEvent(auditEvent{
				Action:      "model_restart",
				Result:      "failed",
				ContainerID: req.ContainerID,
				Error:       err.Error(),
				Summary:     "Failed to start/restart container " + req.ContainerID,
			})
			writeAPIError(w, err)
			return
		}
		if proxyEnabled {
			upsertRoute(routingModelName(model.LaunchSpec.Model, model.LaunchSpec.ServedModelName), model.LaunchSpec.Port)
		}
		appendAuditEvent(auditEvent{
			Action:      "model_restart",
			Result:      "success",
			ContainerID: req.ContainerID,
			Summary:     "Started/restarted container " + req.ContainerID,
		})
		syncMonitoringTargets(opts.Monitoring)
		writeJSON(w, map[string]string{"status": "restarted"})
	}))

	mux.HandleFunc("/api/models/info", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		model := strings.TrimSpace(r.URL.Query().Get("model"))
		info, err := fetchHFModelInfo(model)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		settings := getSettings()
		// One Hub call per request: every check below reuses this result.
		hfInfo := api.KnownHFInfo(info, nil)
		quant, warning := api.DetectModelQuantization(model, settings.HFCache, hfInfo)
		info.Quantization = quant
		info.CompatibilityWarning = warning
		if gpus, gpuErr := api.GetGPUInfo(); gpuErr == nil {
			if compatWarning, compatErr := api.CheckModelQuantizationCompatibility(model, settings.HFCache, hfInfo, gpus); compatErr != nil {
				info.CompatibilityWarning = compatErr.Error()
			} else if compatWarning != "" {
				info.CompatibilityWarning = compatWarning
			}
		}
		if downloadWarning, preflightErr := api.CheckDownloadPreflight(model, settings.HFCache, hfInfo); preflightErr != nil {
			info.DownloadBlockedReason = preflightErr.Error()
		} else {
			info.DownloadWarning = downloadWarning
		}
		downloaded, cachedBytes, cacheErr := api.IsModelDownloaded(model, settings.HFCache)
		cacheWarning := ""
		if cacheErr != nil {
			cacheWarning = cacheErr.Error()
			downloaded = false
			cachedBytes = 0
		}
		writeJSON(w, map[string]interface{}{
			"size_bytes":              info.SizeBytes,
			"downloads":               info.Downloads,
			"likes":                   info.Likes,
			"downloaded":              downloaded,
			"cached_bytes":            cachedBytes,
			"cache_warning":           cacheWarning,
			"quantization":            info.Quantization,
			"compatibility_warning":   info.CompatibilityWarning,
			"download_warning":        info.DownloadWarning,
			"download_blocked_reason": info.DownloadBlockedReason,
		})
	}))

	mux.HandleFunc("/api/models/download", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			Model string `json:"model"`
		}
		if !decodeJSONBody(w, r, &req) {
			return
		}
		if strings.TrimSpace(req.Model) == "" {
			writeJSONError(w, http.StatusBadRequest, "model is required")
			return
		}

		settings := getSettings()
		containerID, err := api.DownloadModel(req.Model, settings.HFCache, settings.HFToken)
		var already api.AlreadyDownloadedError
		if errors.As(err, &already) {
			// 409 plus headers so the UI can say "already downloaded"
			// without parsing the message.
			w.Header().Set("X-Cache-State", "downloaded")
			w.Header().Set("X-Cached-Bytes", strconv.FormatUint(already.Bytes, 10))
			writeJSONError(w, http.StatusConflict, "model is already downloaded")
			return
		}
		if err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, map[string]string{"status": "success", "container_id": containerID})
	}))

	mux.Handle("/api/models/download/progress", apiHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		model := r.URL.Query().Get("model")
		if model == "" {
			writeJSONError(w, http.StatusBadRequest, "model required")
			return
		}
		status, err := api.GetDownloadStatus(model, getSettings().HFCache)
		if err != nil {
			writeAPIError(w, err)
			return
		}
		writeJSON(w, status)
	})))

	mux.HandleFunc("/api/models/logs", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		containerID := r.URL.Query().Get("container_id")
		if containerID == "" {
			writeJSONError(w, http.StatusBadRequest, "container_id is required")
			return
		}
		logs, err := api.GetContainerLogs(containerID)
		if errors.Is(err, api.ErrContainerNotFound) {
			writeJSONError(w, http.StatusNotFound, "container not found")
			return
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("failed to fetch logs: %v", err))
			return
		}
		writeJSON(w, map[string]string{"logs": logs})
	}))

	mux.HandleFunc("/api/models/logs/stream", apiHandler(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		containerID := r.URL.Query().Get("container_id")
		if containerID == "" {
			writeJSONError(w, http.StatusBadRequest, "container_id is required")
			return
		}
		if err := api.CheckManagedContainer(r.Context(), containerID); err != nil {
			if errors.Is(err, api.ErrContainerNotFound) {
				writeJSONError(w, http.StatusNotFound, "container not found")
				return
			}
			writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("failed to inspect container: %v", err))
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")

		flusher, ok := w.(http.Flusher)
		if !ok {
			writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}

		ctx := r.Context()
		stream := api.StreamContainerLogs(ctx, containerID)

		for {
			select {
			case <-ctx.Done():
				return
			case chunk, ok := <-stream:
				if !ok {
					// Channel closed — stream ended.
					fmt.Fprint(w, "event: close\ndata: \n\n")
					flusher.Flush()
					return
				}
				if chunk.Err != nil {
					escaped := strings.ReplaceAll(chunk.Err.Error(), `\`, `\\`)
					escaped = strings.ReplaceAll(escaped, "\r", `\r`)
					fmt.Fprintf(w, "event: error\ndata:%s\n\n", escaped)
					flusher.Flush()
					return
				}
				event := "stderr"
				if chunk.Stdout {
					event = "stdout"
				}
				// Send the exact chunk content (which may contain internal \n).
				// Use multiple "data:" lines for multi-line chunks (standard SSE).
				// The client joins them back with \n, preserving original newlines.
				fmt.Fprintf(w, "event: %s\n", event)
				lines := strings.Split(chunk.Data, "\n")
				for _, line := range lines {
					escaped := strings.ReplaceAll(line, `\`, `\\`)
					escaped = strings.ReplaceAll(escaped, "\r", `\r`)
					fmt.Fprintf(w, "data:%s\n", escaped)
				}
				fmt.Fprint(w, "\n")
				flusher.Flush()
				if ctx.Err() != nil {
					return
				}
			}
		}
	}))
}

func registerStaticRoutes(mux *http.ServeMux) {
	distFS, err := fs.Sub(frontendDist, "frontend/dist")
	if err != nil {
		log.Fatalf("Failed to sub embedded dist fs: %v", err)
	}

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if path == "/" {
			path = "/index.html"
		}

		f, err := distFS.Open(strings.TrimPrefix(path, "/"))
		if err == nil {
			_ = f.Close()
			http.FileServer(http.FS(distFS)).ServeHTTP(w, r)
			return
		}

		file, err := distFS.Open("index.html")
		if err != nil {
			http.Error(w, "index.html not found", http.StatusInternalServerError)
			return
		}
		defer file.Close()
		stat, _ := file.Stat()
		http.ServeContent(w, r, "index.html", stat.ModTime(), file.(io.ReadSeeker))
	})
}

func runDashboard(opts dashboardOptions) {
	if err := ensureSettingsLoadable(); err != nil {
		log.Fatalf("%v", err)
	}
	if err := operationalPreflight(); err != nil {
		log.Fatalf("dashboard prerequisites failed: %v", err)
	}
	hostAddr, err := api.ValidateLocalBindIP(opts.Host)
	if err != nil {
		log.Fatalf("invalid dashboard host: %v", err)
	}
	if err := checkDashboardExposure(hostAddr, os.Getenv(servicePasswordEnv), opts.InsecureNoAuth); err != nil {
		log.Fatal(err)
	}
	if strings.TrimSpace(opts.Port) == "" {
		opts.Port = defaultDashboardPort
	}
	if strings.TrimSpace(opts.Monitoring.TargetsFile) == "" {
		opts.Monitoring.TargetsFile = defaultMonitoringTargetsPath()
	}
	opts.Host = hostAddr.String()
	mux, auth := newDashboardMuxWithOptions(opts)
	server := &http.Server{
		Addr:              api.HostPort(opts.Host, mustParseDashboardPort(opts.Port)),
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		// ReadTimeout/WriteTimeout intentionally left at Go defaults (0 = no timeout).
		// Long-lived SSE streams (/api/models/logs/stream) must not be terminated
		// by global deadlines; client disconnects are handled via r.Context().
	}

	if auth.required() {
		fmt.Println("Dashboard authentication enabled via VLLM_MANAGER_PASSWORD")
	}

	scheme := "http"
	certFile, keyFile := dashboardCertPaths()
	if opts.HTTPSEnabled {
		scheme = "https"
		if err := ensureRuntimeDir(certFile, 0o750); err != nil {
			log.Fatalf("failed to prepare TLS certificate directory: %v", err)
		}
		if err := ensureCerts(certFile, keyFile); err != nil {
			log.Fatalf("failed to generate TLS certificates: %v", err)
		}
	}

	fmt.Printf("Starting vllm-manager server on %s (%s)\n", server.Addr, strings.ToUpper(scheme))
	if opts.Monitoring.Enabled {
		fmt.Printf("Prometheus target sync enabled: %s\n", opts.Monitoring.TargetsFile)
	}

	if opts.ProxyEnabled {
		reconcileRoutingTable(api.ContainerExposureProxy)
	}
	syncMonitoringTargets(opts.Monitoring)

	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(signals)

	serve := func() error {
		if opts.HTTPSEnabled {
			return server.ListenAndServeTLS(certFile, keyFile)
		}
		return server.ListenAndServe()
	}
	if err := serveDashboard(server, serve, signals); err != nil {
		// serveDashboard has already flushed counts and cleared the
		// heartbeat; exit non-zero only for a real server failure.
		log.Fatal(err)
	}
}

// serveDashboard runs the server with the heartbeat and proxy-count flusher
// until it fails or a signal arrives. On a signal it cancels the base
// context of every request (so long-lived log streams return), shuts the
// server down, and returns nil. The flusher's final flush and the heartbeat
// clear always run before it returns.
func serveDashboard(server *http.Server, serve func() error, signals <-chan os.Signal) error {
	baseCtx, cancelBase := context.WithCancel(context.Background())
	defer cancelBase()
	server.BaseContext = func(net.Listener) context.Context { return baseCtx }

	heartbeatStop := startHeartbeatRefresher()
	countFlushStop := startProxyRequestCountFlusher()
	defer func() {
		countFlushStop()
		heartbeatStop()
		clearHeartbeat()
	}()

	errCh := make(chan error, 1)
	go func() { errCh <- serve() }()

	select {
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case sig := <-signals:
		log.Printf("Received %s; shutting down dashboard", sig)
		cancelBase()
		ctx, cancel := context.WithTimeout(context.Background(), dashboardShutdownTimeout)
		defer cancel()
		if err := server.Shutdown(ctx); err != nil {
			log.Printf("dashboard did not shut down cleanly: %v", err)
		}
	}
	return nil
}

func mustParseDashboardPort(port string) int {
	value, err := strconv.Atoi(strings.TrimSpace(port))
	if err != nil || value < 1 || value > 65535 {
		log.Fatalf("invalid dashboard port %q: must be between 1 and 65535", port)
	}
	return value
}

const heartbeatRefreshInterval = 5 * time.Second

// startHeartbeatRefresher writes the dashboard PID and a fresh LastSeen
// timestamp into settings.json on a regular interval so the CLI can detect
// a running dashboard. It returns a stop function the caller should defer.
func startHeartbeatRefresher() func() {
	pid := os.Getpid()
	stop := make(chan struct{})
	if err := writeHeartbeat(pid, time.Now()); err != nil {
		log.Printf("[HEARTBEAT] failed to write initial heartbeat: %v", err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(heartbeatRefreshInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if err := writeHeartbeat(pid, time.Now()); err != nil {
					log.Printf("[HEARTBEAT] failed to refresh heartbeat: %v", err)
				}
			case <-stop:
				return
			}
		}
	}()
	// Wait for the goroutine so no refresh can land after clearHeartbeat.
	return func() { close(stop); <-done }
}

// checkDashboardExposure refuses to expose an unauthenticated dashboard beyond
// loopback: the API drives Docker, which is root on the host.
func checkDashboardExposure(host netip.Addr, password string, insecureNoAuth bool) error {
	if host.IsLoopback() || strings.TrimSpace(password) != "" {
		return nil
	}
	if insecureNoAuth {
		log.Printf("WARNING: dashboard on %s has no password; anyone who can reach it controls Docker on this host", host)
		return nil
	}
	return fmt.Errorf("refusing to bind the dashboard to %s without VLLM_MANAGER_PASSWORD; set a password or pass --insecure-no-auth", host)
}
