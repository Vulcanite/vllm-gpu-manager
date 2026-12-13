package main

import (
	"bytes"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestWriteHeartbeatRefusesToOverwriteCorruptSettings(t *testing.T) {
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	original := []byte(`{"hf_cache": "/x", "hf_token": "secret",}`)
	if err := os.WriteFile(settingsFilePath(), original, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeHeartbeat(os.Getpid(), time.Now()); err == nil {
		t.Fatal("writeHeartbeat() error=nil, want refusal")
	}
	got, err := os.ReadFile(settingsFilePath())
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, original) {
		t.Fatalf("settings file changed:\n%s", got)
	}
	if err := ensureSettingsLoadable(); err == nil || !strings.Contains(err.Error(), "move it aside") {
		t.Fatalf("ensureSettingsLoadable()=%v, want guidance error", err)
	}
	clearHeartbeat()
	if got, _ := os.ReadFile(settingsFilePath()); !bytes.Equal(got, original) {
		t.Fatalf("clearHeartbeat changed the settings file:\n%s", got)
	}
}

func TestWriteHeartbeatRefusesToOverwriteUnreadableSettings(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read mode 0000 files")
	}
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	original := []byte(`{"hf_cache": "/x", "hf_token": "secret"}`)
	if err := os.WriteFile(settingsFilePath(), original, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(settingsFilePath(), 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(settingsFilePath(), 0o600) })
	if err := writeHeartbeat(os.Getpid(), time.Now()); err == nil {
		t.Fatal("writeHeartbeat() error=nil, want refusal")
	}
	_ = os.Chmod(settingsFilePath(), 0o600)
	got, err := os.ReadFile(settingsFilePath())
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, original) {
		t.Fatalf("settings file changed:\n%s", got)
	}
}

func TestMissingSettingsFileUsesDefaultsAndSaves(t *testing.T) {
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	s := getSettings()
	if s.HFCache != normalizeSettings(defaultSettings()).HFCache {
		t.Fatalf("HFCache=%q, want default", s.HFCache)
	}
	if err := ensureSettingsLoadable(); err != nil {
		t.Fatalf("ensureSettingsLoadable()=%v", err)
	}
	if err := writeHeartbeat(os.Getpid(), time.Now()); err != nil {
		t.Fatalf("writeHeartbeat()=%v", err)
	}
	entries, _ := os.ReadDir(".")
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".settings-") {
			t.Fatalf("temp file left behind: %s", e.Name())
		}
	}
}

func TestSettingsRecoverAfterFileIsFixed(t *testing.T) {
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	if err := os.WriteFile(settingsFilePath(), []byte(`{`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ensureSettingsLoadable(); err == nil {
		t.Fatal("want error for corrupt file")
	}
	if err := os.Rename(settingsFilePath(), "settings.json.bak"); err != nil {
		t.Fatal(err)
	}
	if err := writeHeartbeat(os.Getpid(), time.Now()); err != nil {
		t.Fatalf("writeHeartbeat() after moving file aside: %v", err)
	}
}

func TestSaveSettingsPreservesFileOwner(t *testing.T) {
	if os.Geteuid() != 0 {
		t.Skip("needs root to chown")
	}
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	if err := os.WriteFile(settingsFilePath(), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chown(settingsFilePath(), 4321, 4322); err != nil {
		t.Fatal(err)
	}
	if err := writeHeartbeat(os.Getpid(), time.Now()); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(settingsFilePath())
	if err != nil {
		t.Fatal(err)
	}
	st := info.Sys().(*syscall.Stat_t)
	if st.Uid != 4321 || st.Gid != 4322 || info.Mode().Perm() != 0o600 {
		t.Fatalf("owner=%d:%d mode=%v, want 4321:4322 0600", st.Uid, st.Gid, info.Mode().Perm())
	}
}

func TestDefaultServerBindIPIsLoopbackAndExistingValueKept(t *testing.T) {
	if got := defaultSettings().ServerBindIP; got != "127.0.0.1" {
		t.Fatalf("default ServerBindIP=%q, want 127.0.0.1", got)
	}
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	if err := os.WriteFile(settingsFilePath(), []byte(`{"server_bind_ip":"0.0.0.0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := getSettings().ServerBindIP; got != "0.0.0.0" {
		t.Fatalf("ServerBindIP=%q, want existing 0.0.0.0 preserved", got)
	}
}
