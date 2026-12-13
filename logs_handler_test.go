package main

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"vllm-manager/internal/fakedocker"
)

func TestLogEndpointsRefuseUnmanagedContainers(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "")
	fd := fakedocker.New(t)
	fd.Add(fakedocker.Container{ID: "unmanaged1", Name: "postgres", State: "running", Labels: map[string]string{}})
	resetSettingsCache(t, Settings{HFCache: t.TempDir()}, true)
	mux, _ := newDashboardMuxWithOptions(dashboardOptions{})

	for _, path := range []string{"/api/models/logs?container_id=unmanaged1", "/api/models/logs/stream?container_id=unmanaged1", "/api/models/logs?container_id=missing"} {
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, newLocalRequest(http.MethodGet, path, nil))
		if rr.Code != http.StatusNotFound {
			t.Fatalf("%s: status=%d body=%s, want 404", path, rr.Code, rr.Body.String())
		}
	}
	if calls := fd.Called("GET /containers/unmanaged1/logs"); len(calls) != 0 {
		t.Fatalf("logs were read for an unmanaged container: %v", calls)
	}
}
