package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"testing"
	"time"
)

func TestUpdateSettingsPreservesProxyMaxBodyBytes(t *testing.T) {
	t.Chdir(t.TempDir())
	cacheDir := t.TempDir()
	resetSettingsCache(t, Settings{HFCache: cacheDir, ProxyMaxBodyBytes: 64}, true)
	offline := true
	if _, err := updateSettings(SettingsUpdate{HFCache: cacheDir, HFHubOffline: &offline}); err != nil {
		t.Fatalf("updateSettings() error=%v", err)
	}
	if got := getSettings().ProxyMaxBodyBytes; got != 64 {
		t.Fatalf("ProxyMaxBodyBytes=%d, want 64", got)
	}
}

// TestUpdateSettingsPreservesEveryField guards against a future Settings field
// being dropped by updateSettings: every exported field must be populated here
// (the test fails if one is left zero) and must survive an empty update.
func TestUpdateSettingsPreservesEveryField(t *testing.T) {
	t.Chdir(t.TempDir())
	cacheDir := t.TempDir()
	full := Settings{
		HFCache:                 cacheDir,
		HFToken:                 "hf-token",
		VLLMAPIKey:              "vllm-key",
		InferenceAPIKey:         "inference-key",
		ProxyUsers:              []ProxyUser{{Username: "alice", APIKey: "vllm_alicekey", RequestCount: 7}},
		EnableCUDACompatibility: true,
		HFHubOffline:            true,
		VLLMImage:               "vllm/vllm-openai:v0.23.0",
		ServerBindIP:            "127.0.0.1",
		RoutingTable:            map[string]int{"m": 8000},
		ServerAPIKeys:           map[string]string{"vllm-m-8000": "k"},
		Heartbeat:               &Heartbeat{PID: 42, LastSeen: time.Unix(1700000000, 0).UTC()},
		ProxyMaxBodyBytes:       64,
	}
	v := reflect.ValueOf(full)
	for i := 0; i < v.NumField(); i++ {
		if v.Type().Field(i).IsExported() && v.Field(i).IsZero() {
			t.Fatalf("test fixture leaves Settings.%s zero; populate it", v.Type().Field(i).Name)
		}
	}
	resetSettingsCache(t, full, true)
	if _, err := updateSettings(SettingsUpdate{HFCache: cacheDir}); err != nil {
		t.Fatalf("updateSettings() error=%v", err)
	}
	got := reflect.ValueOf(getSettings())
	for i := 0; i < v.NumField(); i++ {
		name := v.Type().Field(i).Name
		if !reflect.DeepEqual(got.Field(i).Interface(), v.Field(i).Interface()) {
			t.Errorf("Settings.%s=%#v after update, want %#v", name, got.Field(i).Interface(), v.Field(i).Interface())
		}
	}
}

func TestUpdateSettingsDoesNotRevertConcurrentRevoke(t *testing.T) {
	t.Chdir(t.TempDir())
	cacheDir := t.TempDir()
	resetSettingsCache(t, Settings{}, false)
	if err := saveSettings(Settings{
		HFCache:    cacheDir,
		ProxyUsers: []ProxyUser{{Username: "alice", APIKey: "vllm_alice"}, {Username: "bob", APIKey: "vllm_bob"}},
	}); err != nil {
		t.Fatal(err)
	}

	reached := make(chan struct{})
	release := make(chan struct{})
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(reached)
		<-release
		w.WriteHeader(http.StatusOK)
	}))
	defer hub.Close()
	previousURL := dockerHubVLLMTagsURL
	dockerHubVLLMTagsURL = hub.URL + "/"
	t.Cleanup(func() { dockerHubVLLMTagsURL = previousURL })

	image := "vllm/vllm-openai:v0.23.0"
	done := make(chan error, 1)
	go func() {
		_, err := updateSettings(SettingsUpdate{HFCache: cacheDir, VLLMImage: &image})
		done <- err
	}()
	<-reached
	if err := revokeProxyUser("alice"); err != nil {
		t.Fatalf("revokeProxyUser() error=%v", err)
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("updateSettings() error=%v", err)
	}
	s := getSettings()
	for _, u := range s.ProxyUsers {
		if u.Username == "alice" {
			t.Fatalf("revoked user alice was restored by updateSettings: %+v", s.ProxyUsers)
		}
	}
	if s.VLLMImage != image {
		t.Fatalf("VLLMImage=%q, want %q", s.VLLMImage, image)
	}
}

func TestCheckVLLMImageTagExistsOnlyFailsOn404(t *testing.T) {
	status := http.StatusNotFound
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
	}))
	defer hub.Close()
	previousURL := dockerHubVLLMTagsURL
	dockerHubVLLMTagsURL = hub.URL + "/"
	t.Cleanup(func() { dockerHubVLLMTagsURL = previousURL })
	if err := checkVLLMImageTagExists("nope"); err == nil {
		t.Fatal("404 should be an error")
	}
	for _, status = range []int{http.StatusOK, http.StatusTooManyRequests, http.StatusInternalServerError} {
		if err := checkVLLMImageTagExists("x"); err != nil {
			t.Fatalf("status %d: error=%v, want nil (could not verify)", status, err)
		}
	}
}

func TestUpdateSettingsRejectsUnsafeHFCache(t *testing.T) {
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{HFCache: t.TempDir()}, true)
	home, _ := os.UserHomeDir()
	for _, dir := range []string{"/", "/etc", "/usr", "/lib64", "relative/cache", home} {
		if _, err := updateSettings(SettingsUpdate{HFCache: dir}); err == nil {
			t.Errorf("updateSettings(hf_cache=%q) error=nil, want rejection", dir)
		}
	}
}
