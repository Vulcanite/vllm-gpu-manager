package api

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/moby/moby/api/types/container"
)

func stubSnapshot(t *testing.T, containers []managedVLLMContainer) {
	t.Helper()
	original := snapshotManagedContainersFn
	t.Cleanup(func() { snapshotManagedContainersFn = original })
	snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) { return containers, nil }
}

func activeServerContainer(model string) managedVLLMContainer {
	labels := map[string]string{
		managedContainerLabel: "true",
		containerKindLabel:    containerKindServer,
		containerModelLabel:   model,
	}
	return managedVLLMContainer{
		id:       "abc123",
		name:     "vllm-test-8000",
		state:    "running",
		labels:   labels,
		metadata: container.InspectResponse{Config: &container.Config{Labels: labels}},
	}
}

func makeCachedModelDir(t *testing.T, hfCache, model string) string {
	t.Helper()
	dir := filepath.Join(hfCache, "hub", modelCacheDirName(model))
	if err := os.MkdirAll(filepath.Join(dir, "snapshots"), 0o755); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestDeleteDownloadedModelRejectsAliasOfActiveModel(t *testing.T) {
	hfCache := t.TempDir()
	dir := makeCachedModelDir(t, hfCache, "Qwen/Qwen3-8B")
	stubSnapshot(t, []managedVLLMContainer{activeServerContainer("Qwen/Qwen3-8B")})

	if err := DeleteDownloadedModel("Qwen--Qwen3-8B", hfCache); err == nil || !strings.Contains(err.Error(), "invalid model id") {
		t.Fatalf("DeleteDownloadedModel(alias) error=%v, want invalid model id", err)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Fatalf("live model cache was removed: %v", err)
	}
	if err := DeleteDownloadedModel("qwen/qwen3-8b", hfCache); err == nil || !strings.Contains(err.Error(), "still references it") {
		t.Fatalf("DeleteDownloadedModel(case variant of active model) error=%v, want in-use error", err)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Fatalf("live model cache was removed: %v", err)
	}
}

func TestDeleteDownloadedModelWaitsForLaunchLock(t *testing.T) {
	hfCache := t.TempDir()
	dir := makeCachedModelDir(t, hfCache, "org/model")
	stubSnapshot(t, nil)

	launchMu.Lock()
	done := make(chan error, 1)
	go func() { done <- DeleteDownloadedModel("org/model", hfCache) }()
	select {
	case err := <-done:
		launchMu.Unlock()
		t.Fatalf("DeleteDownloadedModel returned while launchMu was held: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	if _, err := os.Stat(dir); err != nil {
		launchMu.Unlock()
		t.Fatalf("cache removed while launchMu was held: %v", err)
	}
	launchMu.Unlock()
	select {
	case <-done:
		// The removal itself runs in a Docker container, which may be
		// unavailable here; only the ordering matters for this test.
	case <-time.After(2 * time.Second):
		t.Fatal("DeleteDownloadedModel did not finish after launchMu was released")
	}
}
