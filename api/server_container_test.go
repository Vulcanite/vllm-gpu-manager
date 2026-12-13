package api

import (
	"net/netip"
	"strings"
	"testing"

	"vllm-manager/internal/fakedocker"
)

func TestServerCacheBindReadOnlyWhenOffline(t *testing.T) {
	if got := serverCacheBind("/data/hf", true); got != "/data/hf:/hf_cache:ro" {
		t.Fatalf("offline bind=%q", got)
	}
	if got := serverCacheBind("/data/hf", false); strings.HasSuffix(got, ":ro") {
		t.Fatalf("online bind must stay read-write: %q", got)
	}
}

func TestServerContainerEnvRedirectsModulesCacheWhenReadOnly(t *testing.T) {
	env := strings.Join(serverContainerEnv(startManagedServerArgs{hfHubOffline: true, effectiveAPIKey: "k"}), " ")
	for _, want := range []string{"HF_HOME=/hf_cache", "HF_MODULES_CACHE=/tmp/hf_modules", "HF_HUB_OFFLINE=1", "VLLM_API_KEY=k"} {
		if !strings.Contains(env, want) {
			t.Errorf("env %q missing %s", env, want)
		}
	}
	if env := strings.Join(serverContainerEnv(startManagedServerArgs{}), " "); strings.Contains(env, "HF_MODULES_CACHE") {
		t.Errorf("online env should not redirect modules cache: %q", env)
	}
}

func TestServerContainerUsesShmNotHostIPC(t *testing.T) {
	if serverShmSizeBytes != 16<<30 {
		t.Fatalf("shm size=%d", serverShmSizeBytes)
	}
}

func TestStartManagedServerContainerHostConfig(t *testing.T) {
	fd := fakedocker.New(t)
	addr := netip.MustParseAddr("127.0.0.1")
	err := startManagedServerContainer(startManagedServerArgs{
		containerName:     "vllm-test-8000",
		labels:            map[string]string{managedContainerLabel: "true"},
		launchSpec:        LaunchSpec{Model: "org/m", Port: 8000, GPUs: 1, MemUtil: "0.9"},
		hfCache:           "/data/hf",
		hfHubOffline:      true,
		effectiveAPIKey:   "secret",
		port:              8000,
		hostBindAddr:      addr,
		gpuFlag:           "device=0",
		closeReservedPort: func() {},
	})
	if err != nil {
		t.Fatalf("startManagedServerContainer() error=%v", err)
	}
	if len(fd.CreateBodies) != 1 {
		t.Fatalf("creates=%d", len(fd.CreateBodies))
	}
	body := fd.CreateBodies[0]
	hc := body["HostConfig"].(map[string]any)
	if mode, _ := hc["IpcMode"].(string); mode == "host" {
		t.Fatal("server container must not use host IPC")
	}
	if shm, _ := hc["ShmSize"].(float64); int64(shm) != serverShmSizeBytes {
		t.Fatalf("ShmSize=%v", hc["ShmSize"])
	}
	binds := hc["Binds"].([]any)
	if len(binds) != 1 || binds[0] != "/data/hf:/hf_cache:ro" {
		t.Fatalf("Binds=%v", binds)
	}
	cmd := body["Cmd"].([]any)
	for _, arg := range cmd {
		if arg == "secret" || arg == "--api-key" {
			t.Fatalf("API key leaked into Cmd: %v", cmd)
		}
	}
	envOK := false
	for _, e := range body["Env"].([]any) {
		if e == "VLLM_API_KEY=secret" {
			envOK = true
		}
	}
	if !envOK {
		t.Fatalf("Env missing VLLM_API_KEY: %v", body["Env"])
	}
}
