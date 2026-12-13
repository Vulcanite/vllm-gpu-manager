package api

import (
	"strings"
	"testing"
)

func TestParseNvidiaSMICSVMarksUnknownMemory(t *testing.T) {
	gpus := parseNvidiaSMICSV([]byte("0, GPU-abc, NVIDIA GB10, [N/A], [N/A], [N/A], 3, 12.1\nX, GPU-bad, GPU, 1, 1, 1, 0\n2, [N/A], GPU, 100, 50, 50, 0\n"))
	if len(gpus) != 1 {
		t.Fatalf("got %d GPUs, want 1 (rows with a bad index or UUID skipped): %+v", len(gpus), gpus)
	}
	if !gpus[0].MemoryUnknown || gpus[0].MemoryTotal != 0 {
		t.Fatalf("gpu=%+v, want MemoryUnknown", gpus[0])
	}
}

func TestVRAMPreflightSkipsUnknownMemoryGPU(t *testing.T) {
	hfCache := t.TempDir()
	writeVRAMTestModel(t, hfCache, "org/m", tinyVRAMConfig(1024), 1024)
	gpu := GPUInfo{ID: 0, MemoryUnknown: true}
	if err := CheckModelFitsInVRAM("org/m", hfCache, []GPUInfo{gpu}, 1, ParallelismTensor, "0.9", "128", "auto", 0); err != nil {
		t.Fatalf("preflight failed on unknown-memory GPU: %v", err)
	}
	gpu.MemoryUnknown = false
	if err := CheckModelFitsInVRAM("org/m", hfCache, []GPUInfo{gpu}, 1, ParallelismTensor, "0.9", "128", "auto", 0); err == nil {
		t.Fatal("a GPU really reporting 0 B free should still fail")
	}
}

func TestBestFitWarnsAboutUnknownMemoryGPU(t *testing.T) {
	r := planBestFit(testFitRequest(), testSizingModel(), []GPUInfo{testGPU(0, 80), {ID: 1, MemoryUnknown: true}}, nil)
	found := false
	for _, w := range r.Warnings {
		if strings.Contains(w, "GPU 1") && strings.Contains(w, "unknown") {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings=%v, want an unknown-memory warning", r.Warnings)
	}
	if r.Proposal == nil || len(r.Proposal.GPUIDs) != 1 || r.Proposal.GPUIDs[0] != 0 {
		t.Fatalf("proposal=%+v, want GPU 0 only", r.Proposal)
	}
}
