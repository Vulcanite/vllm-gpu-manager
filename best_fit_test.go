package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"vllm-manager/api"
)

func TestBestFitHTTPContract(t *testing.T) {
	original := calculateBestFit
	t.Cleanup(func() { calculateBestFit = original })
	calls := 0
	calculateBestFit = func(cache string, req api.BestFitRequest) (api.BestFitResponse, error) {
		calls++
		if req.Model != "test/model" {
			t.Fatalf("wrong request: %+v", req)
		}
		return api.BestFitResponse{Status: "cannot_fit", Reasons: []string{"test allocation"}}, nil
	}
	for _, tt := range []struct {
		name, method, body string
		code               int
		called             bool
	}{
		{"valid", http.MethodPost, `{"model":"test/model","purpose":"coding","gpu_mode":"automatic"}`, 200, true},
		{"wrong method", http.MethodGet, "", 405, false},
		{"unknown fields", http.MethodPost, `{"model":"test/model","cache_path":"/secret"}`, 400, false},
		{"malformed", http.MethodPost, `{`, 400, false},
		{"trailing object", http.MethodPost, `{"model":"test/model"} {}`, 400, false},
		{"trailing garbage", http.MethodPost, `{"model":"test/model"} abc`, 400, false},
		{"too large", http.MethodPost, `{"model":"` + strings.Repeat("a", 17000) + `"}`, 400, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			before := calls
			w := httptest.NewRecorder()
			bestFitHandler(w, httptest.NewRequest(tt.method, "/api/models/best-fit", strings.NewReader(tt.body)))
			if w.Code != tt.code {
				t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
			}
			if (calls > before) != tt.called {
				t.Fatal("unexpected calculator invocation")
			}
			if tt.code == 200 {
				var r api.BestFitResponse
				if err := json.Unmarshal(w.Body.Bytes(), &r); err != nil || r.Status != "cannot_fit" {
					t.Fatalf("structured outcome lost: %s", w.Body)
				}
			}
		})
	}
}
func TestBestFitHTTPErrors(t *testing.T) {
	original := calculateBestFit
	t.Cleanup(func() { calculateBestFit = original })
	for _, tt := range []struct {
		err  error
		code int
	}{{api.ValidationError{Detail: "invalid purpose"}, 400}, {errors.New("GPU integration unavailable"), 500}} {
		calculateBestFit = func(string, api.BestFitRequest) (api.BestFitResponse, error) { return api.BestFitResponse{}, tt.err }
		w := httptest.NewRecorder()
		bestFitHandler(w, httptest.NewRequest(http.MethodPost, "/api/models/best-fit", strings.NewReader(`{}`)))
		if w.Code != tt.code {
			t.Fatalf("got %d: %s", w.Code, w.Body)
		}
	}
}
func TestBestFitEndpointRequiresAuthentication(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "best-fit-test-secret")
	mux, _ := newDashboardMuxWithOptions(dashboardOptions{})
	w := httptest.NewRecorder()
	r := httptest.NewRequest(http.MethodPost, "http://localhost/api/models/best-fit", strings.NewReader(`{}`))
	r.Header.Set("Origin", "http://localhost")
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusUnauthorized {
		t.Fatalf("unprotected endpoint: %d %s", w.Code, w.Body)
	}
}
