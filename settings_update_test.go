package main

import (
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
