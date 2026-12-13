package api

import (
	"errors"
	"testing"
	"time"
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
	fd := newFakeDocker(t)
	stubHFInfoUnavailable(t)
	stubGPUInfo(t, func() ([]GPUInfo, error) { return nil, errors.New("no gpus") })
	fd.startErr = func(string) (int, string) { return 500, "boom" }
	hfCache := t.TempDir()

	if _, err := DownloadModel("org/model", hfCache, ""); err == nil {
		t.Fatal("DownloadModel() error=nil, want start failure")
	}
	if got := fd.called("DELETE /containers/"); len(got) != 1 {
		t.Fatalf("container removes=%v, want exactly one", got)
	}

	fd.startErr = nil
	if _, err := DownloadModel("org/model", hfCache, ""); err != nil {
		t.Fatalf("second DownloadModel() error=%v, want success", err)
	}
}

func TestDownloadModelReplacesStaleCreatedContainer(t *testing.T) {
	fd := newFakeDocker(t)
	stubHFInfoUnavailable(t)
	stubGPUInfo(t, func() ([]GPUInfo, error) { return nil, errors.New("no gpus") })
	labels := map[string]string{
		managedContainerLabel: "true",
		containerKindLabel:    containerKindDownload,
		containerModelLabel:   "org/model",
	}
	fd.add(fakeDockerContainer{ID: "stale1", Name: "vllm-download-model-1", State: "created", Labels: labels, Created: time.Now().Add(-5 * time.Minute)})
	fd.add(fakeDockerContainer{ID: "fresh1", Name: "vllm-download-other-1", State: "created", Labels: map[string]string{
		managedContainerLabel: "true", containerKindLabel: containerKindDownload, containerModelLabel: "org/other",
	}})

	if _, err := DownloadModel("org/model", t.TempDir(), ""); err != nil {
		t.Fatalf("DownloadModel() error=%v, want stale container replaced", err)
	}
	if got := fd.called("DELETE /containers/stale1"); len(got) != 1 {
		t.Fatalf("stale container not removed; calls=%v", fd.called(""))
	}
	if _, err := DownloadModel("org/other", t.TempDir(), ""); err == nil {
		t.Fatal("fresh created download container should still block")
	}
}
