package main

import (
	"encoding/json"
	"net"
	"net/http"
	"os"
	"syscall"
	"testing"
	"time"

	"vllm-manager/internal/fakedocker"
)

func TestServeDashboardShutsDownWithOpenLogStream(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "")
	t.Chdir(t.TempDir())
	resetSettingsCache(t, Settings{}, false)
	if err := saveSettings(Settings{HFCache: t.TempDir()}); err != nil {
		t.Fatal(err)
	}
	fd := fakedocker.New(t)
	fd.LogsFollowBlocks = true
	fd.Add(fakedocker.Container{ID: "c1managed", Name: "vllm-test-8000", State: "running", Labels: map[string]string{"vllm-manager.managed": "true"}})

	mux, _ := newDashboardMuxWithOptions(dashboardOptions{})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := &http.Server{Handler: mux}
	signals := make(chan os.Signal, 1)
	done := make(chan error, 1)
	go func() { done <- serveDashboard(server, func() error { return server.Serve(ln) }, signals) }()

	go func() {
		resp, err := http.Get("http://" + ln.Addr().String() + "/api/models/logs/stream?container_id=c1managed")
		if err == nil {
			resp.Body.Close()
		}
	}()
	deadline := time.Now().Add(2 * time.Second)
	for len(fd.Called("GET /containers/c1managed/logs")) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("log stream never reached the Docker logs endpoint")
		}
		time.Sleep(10 * time.Millisecond)
	}

	signals <- syscall.SIGTERM
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("serveDashboard() error=%v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("serveDashboard did not return within 2s with a log stream open")
	}

	raw, err := os.ReadFile(settingsFilePath())
	if err != nil {
		t.Fatal(err)
	}
	var onDisk map[string]any
	if err := json.Unmarshal(raw, &onDisk); err != nil {
		t.Fatal(err)
	}
	if _, ok := onDisk["heartbeat"]; ok {
		t.Fatalf("heartbeat not cleared: %s", raw)
	}
}
