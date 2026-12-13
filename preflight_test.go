package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"vllm-manager/internal/fakedocker"
)

func TestCommandRequiresOperationalPreflight(t *testing.T) {
	tests := []struct {
		path        []string
		hasChildren bool
		want        bool
	}{
		{path: []string{"vllm-manager", "gpu", "list"}, want: true},
		{path: []string{"vllm-manager", "model", "active"}, want: true},
		{path: []string{"vllm-manager", "cache", "delete"}, want: true},
		{path: []string{"vllm-manager", "settings", "get"}, want: false},
		{path: []string{"vllm-manager", "doctor"}, want: false},
		{path: []string{"vllm-manager", "version"}, want: false},
		{path: []string{"vllm-manager", "model"}, hasChildren: true, want: false},
	}
	for _, tt := range tests {
		root := &cobra.Command{Use: tt.path[0]}
		parent := root
		for _, part := range tt.path[1:] {
			child := &cobra.Command{Use: part}
			parent.AddCommand(child)
			parent = child
		}
		if tt.hasChildren {
			parent.AddCommand(&cobra.Command{Use: "child"})
		}
		if got := commandRequiresOperationalPreflight(parent); got != tt.want {
			t.Fatalf("commandRequiresOperationalPreflight(%q)=%v, want %v", parent.CommandPath(), got, tt.want)
		}
	}
}

func TestStrictOperationalPreflightReportsRequiredFailures(t *testing.T) {
	previous := runDoctorReport
	t.Cleanup(func() { runDoctorReport = previous })
	runDoctorReport = func() doctorReport {
		return doctorReport{
			OK: false,
			Checks: []doctorCheck{
				{Name: "Docker API", Status: doctorFail, Detail: "unavailable", Require: true},
				{Name: "CUDA toolkit", Status: doctorWarn, Detail: "optional", Require: false},
			},
		}
	}

	err := strictOperationalPreflight()
	if err == nil || !strings.Contains(err.Error(), "Docker API: unavailable") || strings.Contains(err.Error(), "CUDA toolkit") {
		t.Fatalf("strictOperationalPreflight() error=%v", err)
	}
}

func TestStrictOperationalPreflightPassesHealthyReport(t *testing.T) {
	previous := runDoctorReport
	t.Cleanup(func() { runDoctorReport = previous })
	runDoctorReport = func() doctorReport { return doctorReport{OK: true} }
	if err := strictOperationalPreflight(); err != nil {
		t.Fatalf("strictOperationalPreflight() error=%v", err)
	}
}

func TestGPUListPreflightNeverCreatesContainers(t *testing.T) {
	fd := fakedocker.New(t)
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	previous := preflightNvidiaSMI
	t.Cleanup(func() { preflightNvidiaSMI = previous })
	preflightNvidiaSMI = func() error { return nil }

	var out, errOut bytes.Buffer
	cmd := newCLICommand(&out, &errOut)
	cmd.SetArgs([]string{"gpu", "list"})
	_ = cmd.Execute() // nvidia-smi is absent here; only the preflight matters.

	if calls := fd.Called("POST /containers/create"); len(calls) != 0 {
		t.Fatalf("gpu list created containers: %v", calls)
	}
	if calls := fd.Called("POST /images/create"); len(calls) != 0 {
		t.Fatalf("gpu list pulled images: %v", calls)
	}
}

func TestCommandNeedsGPU(t *testing.T) {
	root := newCLICommand(&bytes.Buffer{}, &bytes.Buffer{})
	for path, want := range map[string]bool{"gpu list": true, "model start": true, "model active": false, "cache delete": false} {
		c, _, err := root.Find(strings.Fields(path))
		if err != nil {
			t.Fatal(err)
		}
		if got := commandNeedsGPU(c); got != want {
			t.Errorf("commandNeedsGPU(%q)=%v, want %v", path, got, want)
		}
	}
}
