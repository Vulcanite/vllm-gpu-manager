package main

import (
	"strings"
	"testing"
)

func TestModelDownloadCommandHonoursDashboardGuard(t *testing.T) {
	resetSettingsCache(t, Settings{HFCache: t.TempDir()}, true)
	t.Chdir(t.TempDir())
	prevLive := dashboardLiveForTest
	dashboardLiveForTest = func() bool { return true }
	t.Cleanup(func() { dashboardLiveForTest = prevLive })
	calls := 0
	prevDownload := downloadModelForCLI
	downloadModelForCLI = func(string, string, string) (string, error) {
		calls++
		return "download-container", nil
	}
	t.Cleanup(func() { downloadModelForCLI = prevDownload })

	opts := cliOptions{JSON: true}
	cmd := newModelDownloadCommand(&opts)
	cmd.SetArgs([]string{"Qwen/Qwen2.5-0.5B-Instruct"})
	cmd.SilenceUsage, cmd.SilenceErrors = true, true
	err := cmd.Execute()
	if err == nil || !strings.Contains(err.Error(), "dashboard is running") {
		t.Fatalf("download with live dashboard error=%v, want refusal", err)
	}
	if calls != 0 {
		t.Fatalf("download started %d time(s) despite the guard", calls)
	}

	cmd = newModelDownloadCommand(&opts)
	cmd.SetArgs([]string{"--force", "Qwen/Qwen2.5-0.5B-Instruct"})
	cmd.SilenceUsage, cmd.SilenceErrors = true, true
	if _, err := captureStdout(t, cmd.Execute); err != nil {
		t.Fatalf("download --force error=%v", err)
	}
	if calls != 1 {
		t.Fatalf("download calls=%d, want 1 with --force", calls)
	}
}
