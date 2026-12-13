package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestLoginRateLimitHoldsUnderConcurrency(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "correct-horse")
	auth := newDashboardAuth()
	const n = 20
	codes := make([]int, n)
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			req := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"password":"wrong"}`))
			req.RemoteAddr = "192.0.2.10:5555"
			rr := httptest.NewRecorder()
			auth.loginHandler(rr, req)
			codes[i] = rr.Code
		}(i)
	}
	close(start)
	wg.Wait()
	unauthorized, limited := 0, 0
	for _, c := range codes {
		switch c {
		case http.StatusUnauthorized:
			unauthorized++
		case http.StatusTooManyRequests:
			limited++
		default:
			t.Fatalf("unexpected status %d", c)
		}
	}
	if unauthorized > loginRateLimitMax || unauthorized+limited != n {
		t.Fatalf("401s=%d 429s=%d, want at most %d 401s", unauthorized, limited, loginRateLimitMax)
	}
}

func TestSuccessfulLoginClearsAttempts(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "pw")
	auth := newDashboardAuth()
	login := func(pw string) int {
		req := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"password":"`+pw+`"}`))
		req.RemoteAddr = "192.0.2.11:1"
		rr := httptest.NewRecorder()
		auth.loginHandler(rr, req)
		return rr.Code
	}
	for i := 0; i < loginRateLimitMax-1; i++ {
		login("bad")
	}
	if code := login("pw"); code != http.StatusOK {
		t.Fatalf("login status=%d", code)
	}
	if code := login("bad"); code != http.StatusUnauthorized {
		t.Fatalf("after success, next failure status=%d, want 401", code)
	}
}

func TestLoginRejectsOversizedBody(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "pw")
	resetSettingsCache(t, Settings{HFCache: t.TempDir()}, true)
	mux, _ := newDashboardMuxWithOptions(dashboardOptions{})
	body := `{"password":"` + strings.Repeat("a", 2<<20) + `"}`
	req := newLocalRequest(http.MethodPost, "/api/auth/login", strings.NewReader(body))
	rr := httptest.NewRecorder()
	mux.ServeHTTP(rr, req)
	if rr.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("status=%d, want 413", rr.Code)
	}
}
