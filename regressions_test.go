package main

import (
	"bytes"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"vllm-manager/api"
)

const storedSettings = `{"hf_cache":"/tmp","hf_token":"hf_secret","proxy_users":[{"username":"alice","api_key":"vllm_a","request_count":3}],"proxy_max_body_bytes":99999999}`

func writeStoredSettings(t *testing.T, content string) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv(stateDirEnv, dir)
	resetSettingsCache(t, Settings{}, false)
	path := filepath.Join(dir, "settings.json")
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestUnusableSettingsFileIsNeverOverwritten(t *testing.T) {
	writers := map[string]func() error{
		"heartbeat":       func() error { return writeHeartbeat(1, time.Now()) },
		"request counts":  flushProxyRequestCounts,
		"settings update": func() error { _, err := updateSettings(SettingsUpdate{HFCache: "/tmp"}); return err },
		"routing table":   func() error { return replaceRoutingTable(map[string]int{"m": 8000}) },
		"proxy user":      func() error { _, err := createProxyUser("bob"); return err },
	}
	for name, content := range map[string]string{"typo": strings.Replace(storedSettings, `"/tmp",`, `"/tmp"`, 1), "empty": ""} {
		path := writeStoredSettings(t, content)
		if err := checkSettingsReadable(); err == nil {
			t.Fatalf("%s: checkSettingsReadable() error=nil", name)
		}
		for writer, write := range writers {
			if err := write(); err == nil {
				t.Errorf("%s: %s saved over a file that could not be parsed", name, writer)
			}
		}
		upsertRoute("m", 8000)
		clearHeartbeat()
		if got, _ := os.ReadFile(path); string(got) != content {
			t.Fatalf("%s: file changed to %s", name, got)
		}
	}
}

func TestSettingsFileBrokenWhileRunningKeepsLoadedValues(t *testing.T) {
	path := writeStoredSettings(t, storedSettings)
	if err := checkSettingsReadable(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := writeHeartbeat(1, time.Now()); err == nil {
		t.Fatal("writeHeartbeat() error=nil")
	}
	clearHeartbeat()
	if got := getSettings().HFToken; got != "hf_secret" {
		t.Fatalf("token=%q, want the loaded value", got)
	}
	if got, _ := os.ReadFile(path); string(got) != "{" {
		t.Fatalf("file changed to %s", got)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestUpdateSettingsKeepsChangesMadeMeanwhile(t *testing.T) {
	writeStoredSettings(t, storedSettings)
	original := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = original })
	// The Docker Hub tag check is the slow step a revoke can overlap with.
	http.DefaultTransport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		if err := revokeProxyUser("alice"); err != nil {
			t.Errorf("revokeProxyUser() error=%v", err)
		}
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{}"))}, nil
	})
	image := "vllm/vllm-openai:v0.23.0"
	if _, err := updateSettings(SettingsUpdate{HFCache: "/tmp", VLLMImage: &image}); err != nil {
		t.Fatal(err)
	}
	got := getSettings()
	if _, ok := authenticateProxyUser("Bearer vllm_a", got.ProxyUsers); ok {
		t.Fatal("revoked proxy key works again after saving settings")
	}
	if got.ProxyMaxBodyBytes != 99999999 || got.HFToken != "hf_secret" {
		t.Fatalf("settings lost values: %+v", got)
	}
}

func TestLoginRejectsHugeBody(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "right")
	body := `{"password":"` + strings.Repeat("a", 2*maxJSONBodyBytes) + `"}`
	rr := httptest.NewRecorder()
	newDashboardAuth().loginHandler(rr, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)))
	if rr.Code != http.StatusBadRequest || !strings.Contains(rr.Body.String(), "too large") {
		t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
	}
}

func TestLoginLimitHoldsForRequestsSentTogether(t *testing.T) {
	t.Setenv("VLLM_MANAGER_PASSWORD", "right")
	server := httptest.NewServer(http.HandlerFunc(newDashboardAuth().loginHandler))
	defer server.Close()
	conns := make([]net.Conn, 40)
	for i := range conns {
		conn, err := net.Dial("tcp", server.Listener.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close()
		fmt.Fprint(conn, "POST / HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: 16\r\n\r\n{\"password\"")
		conns[i] = conn
	}
	time.Sleep(100 * time.Millisecond)
	var mu sync.Mutex
	var wg sync.WaitGroup
	checked := 0
	for _, conn := range conns {
		wg.Add(1)
		go func() {
			defer wg.Done()
			fmt.Fprint(conn, `:"x"}`)
			reply, _ := io.ReadAll(conn)
			if bytes.Contains(reply, []byte(" 401 ")) {
				mu.Lock()
				checked++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if checked != loginRateLimitMax {
		t.Fatalf("%d guesses were checked, want %d", checked, loginRateLimitMax)
	}
}

func runningProxyModel(name string, port int) api.ActiveModel {
	return api.ActiveModel{Model: name, Port: fmt.Sprint(port), State: "running", Exposure: api.ContainerExposureProxy, LaunchSpec: &api.LaunchSpec{Model: name, Port: port}}
}

func stubManagedModels(t *testing.T, models ...api.ActiveModel) {
	t.Helper()
	original := listManagedModels
	t.Cleanup(func() { listManagedModels = original })
	listManagedModels = func() ([]api.ActiveModel, error) { return models, nil }
}

func TestStoppingOneCopyRoutesToTheOther(t *testing.T) {
	writeStoredSettings(t, storedSettings)
	stubManagedModels(t, runningProxyModel("org/m", 8001), runningProxyModel("org/unrouted", 8005))
	upsertRoute("org/other", 8003)
	upsertRoute("org/m", 8001)
	upsertRoute("org/m", 8002)

	releaseRouteForPort(8002)

	want := map[string]int{"org/m": 8001, "org/other": 8003}
	if got := getSettings().RoutingTable; !reflect.DeepEqual(got, want) {
		t.Fatalf("routes=%v, want %v", got, want)
	}
}

func TestPerServerKeySurvivesStopAndGoesWithRemove(t *testing.T) {
	writeStoredSettings(t, storedSettings)
	stubManagedModels(t)
	upsertRoute("org/m", 8001)
	upsertServerAPIKey("vllm-m-8001", "custom")

	releaseRouteForPort(8001)
	if got := getSettings(); got.ServerAPIKeys["vllm-m-8001"] != "custom" || len(got.RoutingTable) != 0 {
		t.Fatalf("after stop: keys=%v routes=%v", got.ServerAPIKeys, got.RoutingTable)
	}
	cleanupModelStateForActiveModel(api.ActiveModel{ContainerName: "vllm-m-8001", Port: "8001"})
	if got := getSettings().ServerAPIKeys; len(got) != 0 {
		t.Fatalf("after remove: keys=%v", got)
	}
}

func TestEnsureCertsRenewsOnlyOwnExpiringCertificate(t *testing.T) {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	day := 24 * time.Hour
	for _, tt := range []struct {
		name    string
		org     string
		expires time.Duration
		renewed bool
	}{
		{"own expired", "vLLM GPU Manager", -day, true},
		{"own expiring soon", "vLLM GPU Manager", 30 * day, true},
		{"own valid", "vLLM GPU Manager", 300 * day, false},
		{"user supplied expired", "Example Corp", -day, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			certFile, keyFile := filepath.Join(t.TempDir(), "server.crt"), filepath.Join(t.TempDir(), "server.key")
			template := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{Organization: []string{tt.org}}, NotBefore: time.Now().Add(-400 * day), NotAfter: time.Now().Add(tt.expires)}
			der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
			if err != nil {
				t.Fatal(err)
			}
			before := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
			if err := os.WriteFile(certFile, before, 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(keyFile, []byte("key"), 0600); err != nil {
				t.Fatal(err)
			}
			if err := ensureCerts(certFile, keyFile); err != nil {
				t.Fatal(err)
			}
			after, _ := os.ReadFile(certFile)
			if renewed := !bytes.Equal(before, after); renewed != tt.renewed {
				t.Fatalf("renewed=%t, want %t", renewed, tt.renewed)
			}
		})
	}
}

func TestAuditLogReadsLongLinesAndRotates(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(stateDirEnv, dir)
	appendAuditEvent(auditEvent{Action: "long", Error: strings.Repeat("x", 200_000)})
	events, err := readAuditEvents(10)
	if err != nil || len(events) != 1 {
		t.Fatalf("events=%d err=%v", len(events), err)
	}

	path := filepath.Join(dir, "audit.log")
	if err := os.Truncate(path, maxAuditLogBytes); err != nil {
		t.Fatal(err)
	}
	appendAuditEvent(auditEvent{Action: "after rotation"})
	info, err := os.Stat(path)
	if err != nil || info.Size() > 1000 {
		t.Fatalf("audit.log was not rotated: %v %v", info, err)
	}
	events, err = readAuditEvents(10)
	if err != nil || len(events) != 2 || events[0].Action != "after rotation" || events[1].Action != "long" {
		t.Fatalf("events=%d err=%v, want newest first across both files", len(events), err)
	}
}
