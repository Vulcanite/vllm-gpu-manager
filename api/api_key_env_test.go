package api

import (
	"net"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/moby/moby/api/types/container"
)

func TestBuildActiveModelRecoversAPIKeyFromEnvAndLegacyCmd(t *testing.T) {
	labels := map[string]string{managedContainerLabel: "true", containerKindLabel: containerKindServer}
	envContainer := managedVLLMContainer{
		id: "a", name: "vllm-a-8000", state: "running", labels: labels,
		metadata: container.InspectResponse{Config: &container.Config{
			Labels: labels,
			Env:    []string{"HF_HOME=/hf_cache", "VLLM_API_KEY=env-key"},
			Cmd:    []string{"--model", "org/m", "--port", "8000"},
		}},
	}
	model, ok := buildActiveModel(envContainer)
	if !ok || model.APIKey != "env-key" {
		t.Fatalf("APIKey=%q ok=%v, want env-key", model.APIKey, ok)
	}

	legacy := envContainer
	legacy.metadata = container.InspectResponse{Config: &container.Config{
		Labels: labels,
		Cmd:    []string{"--model", "org/m", "--port", "8000", "--api-key", "cmd-key"},
	}}
	model, ok = buildActiveModel(legacy)
	if !ok || model.APIKey != "cmd-key" {
		t.Fatalf("legacy APIKey=%q ok=%v, want cmd-key", model.APIKey, ok)
	}
}

func TestVLLMAPIKeyEnv(t *testing.T) {
	if got := vllmAPIKeyEnv(""); got != nil {
		t.Fatalf("empty key env=%v, want nil", got)
	}
	if got := vllmAPIKeyEnv("k"); len(got) != 1 || got[0] != "VLLM_API_KEY=k" {
		t.Fatalf("env=%v", got)
	}
}

func TestHTTPHealthProbeSendsKeyInHeader(t *testing.T) {
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{"data":[{"max_model_len":4096}]}`))
	}))
	defer srv.Close()
	_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	ready, maxLen := dockerActiveModelHealthProbe("unused", "0.0.0.0", port, "default", "secret")
	if !ready || maxLen != "4096" {
		t.Fatalf("ready=%v maxLen=%q", ready, maxLen)
	}
	if gotAuth != "Bearer secret" {
		t.Fatalf("Authorization=%q", gotAuth)
	}
}
