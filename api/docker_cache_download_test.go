package api

import (
	"errors"
	"testing"
	"time"

	"vllm-manager/internal/fakedocker"
)

func stubHFInfoUnavailable(t *testing.T) {
	t.Helper()
	original := fetchHFModelInfoFn
	t.Cleanup(func() { fetchHFModelInfoFn = original })
	fetchHFModelInfoFn = func(string, string) (HFModelInfo, error) {
		return HFModelInfo{}, errors.New("hub unavailable in tests")
	}
}

func TestDownloadModelRemovesContainerWhenStartFails(t *testing.T) {
	fd := fakedocker.New(t)
	stubHFInfoUnavailable(t)
	stubGPUInfo(t, func() ([]GPUInfo, error) { return nil, errors.New("no gpus") })
	fd.StartErr = func(string) (int, string) { return 500, "boom" }
	hfCache := t.TempDir()

	if _, err := DownloadModel("org/model", hfCache, ""); err == nil {
		t.Fatal("DownloadModel() error=nil, want start failure")
	}
	if got := fd.Called("DELETE /containers/"); len(got) != 1 {
		t.Fatalf("container removes=%v, want exactly one", got)
	}

	fd.StartErr = nil
	if _, err := DownloadModel("org/model", hfCache, ""); err != nil {
		t.Fatalf("second DownloadModel() error=%v, want success", err)
	}
}

func TestDownloadModelReplacesStaleCreatedContainer(t *testing.T) {
	fd := fakedocker.New(t)
	stubHFInfoUnavailable(t)
	stubGPUInfo(t, func() ([]GPUInfo, error) { return nil, errors.New("no gpus") })
	labels := map[string]string{
		managedContainerLabel: "true",
		containerKindLabel:    containerKindDownload,
		containerModelLabel:   "org/model",
	}
	fd.Add(fakedocker.Container{ID: "stale1", Name: "vllm-download-model-1", State: "created", Labels: labels, Created: time.Now().Add(-5 * time.Minute)})
	fd.Add(fakedocker.Container{ID: "fresh1", Name: "vllm-download-other-1", State: "created", Labels: map[string]string{
		managedContainerLabel: "true", containerKindLabel: containerKindDownload, containerModelLabel: "org/other",
	}})

	if _, err := DownloadModel("org/model", t.TempDir(), ""); err != nil {
		t.Fatalf("DownloadModel() error=%v, want stale container replaced", err)
	}
	if got := fd.Called("DELETE /containers/stale1"); len(got) != 1 {
		t.Fatalf("stale container not removed; calls=%v", fd.Called(""))
	}
	if _, err := DownloadModel("org/other", t.TempDir(), ""); err == nil {
		t.Fatal("fresh created download container should still block")
	}
}
