package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"vllm-manager/internal/fakedocker"
)

func runSettingsSet(t *testing.T, stdin string, args ...string) (string, error) {
	t.Helper()
	var out, errOut bytes.Buffer
	cmd := newCLICommand(&out, &errOut)
	cmd.SetIn(strings.NewReader(stdin))
	cmd.SetArgs(append([]string{"settings", "set"}, args...))
	err := cmd.Execute()
	return errOut.String(), err
}

func TestSettingsSetReadsSecretsFromFileAndStdin(t *testing.T) {
	t.Chdir(t.TempDir())
	fakedocker.New(t)
	resetSettingsCache(t, Settings{}, false)
	cache := t.TempDir()
	tokenFile := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(tokenFile, []byte("hf_fromfile\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	stderr, err := runSettingsSet(t, "key-from-stdin\n", "--hf-cache", cache, "--hf-token-file", tokenFile, "--vllm-api-key-file", "-")
	if err != nil {
		t.Fatalf("settings set error=%v", err)
	}
	if strings.Contains(stderr, "warning") {
		t.Fatalf("unexpected warning: %s", stderr)
	}
	s := getSettings()
	if s.HFToken != "hf_fromfile" || s.VLLMAPIKey != "key-from-stdin" {
		t.Fatalf("HFToken=%q VLLMAPIKey=%q", s.HFToken, s.VLLMAPIKey)
	}
}

func TestSettingsSetWarnsAboutSecretFlags(t *testing.T) {
	t.Chdir(t.TempDir())
	fakedocker.New(t)
	resetSettingsCache(t, Settings{}, false)
	stderr, err := runSettingsSet(t, "", "--hf-cache", t.TempDir(), "--hf-token", "hf_x")
	if err != nil {
		t.Fatalf("settings set error=%v", err)
	}
	if !strings.Contains(stderr, "--hf-token-file") {
		t.Fatalf("stderr=%q, want a warning pointing at --hf-token-file", stderr)
	}
	if _, err := runSettingsSet(t, "", "--hf-token", "a", "--hf-token-file", "-"); err == nil {
		t.Fatal("--hf-token with --hf-token-file should be rejected")
	}
}
