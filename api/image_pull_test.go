package api

import (
	"strings"
	"testing"
	"time"

	"vllm-manager/internal/fakedocker"
)

// TestImagePullRunsOutsideLaunchLock drives StartModel against a fake Docker
// daemon whose image is missing and whose pull is slow, and checks that
// launchMu is free while the pull runs.
func TestImagePullRunsOutsideLaunchLock(t *testing.T) {
	fd := fakedocker.New(t)
	fd.ImageMissing = true
	fd.PullDelay = 50 * time.Millisecond
	lockHeldDuringPull := false
	fd.PullHook = func() {
		if launchMu.TryLock() {
			launchMu.Unlock()
		} else {
			lockHeldDuringPull = true
		}
	}
	hfCache := t.TempDir()
	writeVRAMTestModel(t, hfCache, "test/alpha", tinyVRAMConfig(1024), 1024)
	stubGPUInfo(t, func() ([]GPUInfo, error) {
		return []GPUInfo{{ID: 0, MemoryTotal: 16 << 30, MemoryFree: 16 << 30, ComputeCapability: "9.0"}}, nil
	})
	original := startManagedServerFn
	t.Cleanup(func() { startManagedServerFn = original })
	startManagedServerFn = func(startManagedServerArgs) error { return nil }
	originalSnapshot := snapshotManagedContainersFn
	t.Cleanup(func() { snapshotManagedContainersFn = originalSnapshot })
	snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) { return nil, nil }

	cfg := launchConfigForTest("test/alpha")
	cfg.Port = freeTCPPort(t)
	cfg.GPUIDs = "0"
	cfg.MemUtil = "0.9"
	cfg.MaxLen = "128"
	cfg.HFCache = hfCache
	cfg.HostBindIP = "127.0.0.1"
	if err := StartModel(cfg); err != nil {
		t.Fatalf("StartModel() error=%v", err)
	}
	if len(fd.Called("POST /images/create")) != 1 {
		t.Fatalf("expected one pull, calls=%v", fd.Called(""))
	}
	if lockHeldDuringPull {
		t.Fatal("launchMu was held during the image pull")
	}
}

func TestStartManagedServerContainerFailsFastWithoutLocalImage(t *testing.T) {
	fd := fakedocker.New(t)
	fd.ImageMissing = true
	err := startManagedServerContainer(startManagedServerArgs{containerName: "vllm-x-1", launchSpec: LaunchSpec{Model: "m", Port: 1, GPUs: 1}, port: 1, gpuFlag: "device=0", closeReservedPort: func() {}})
	if err == nil || !strings.Contains(err.Error(), "not available locally") {
		t.Fatalf("err=%v, want fail-fast missing-image error", err)
	}
	if len(fd.Called("POST /images/create")) != 0 {
		t.Fatal("must not pull inside the locked section")
	}
}
