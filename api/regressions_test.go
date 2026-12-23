package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/moby/moby/api/types/container"
)

// fakeDocker answers the Docker API calls used to launch a container and
// records the ones that change something.
type fakeDocker struct {
	mu           sync.Mutex
	calls        []string
	imageMissing bool
	failOn       string
	managed      bool
	logDriver    string
	createBody   map[string]any
	logTail      string
}

func (f *fakeDocker) start(t *testing.T) {
	t.Helper()
	server := httptest.NewServer(f)
	t.Cleanup(server.Close)
	t.Setenv("DOCKER_HOST", "tcp://"+strings.TrimPrefix(server.URL, "http://"))
	t.Setenv("DOCKER_TLS_VERIFY", "")
	t.Setenv("DOCKER_CERT_PATH", "")
}

var apiVersionPrefix = regexp.MustCompile(`^/v[0-9.]+`)

func (f *fakeDocker) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	path := apiVersionPrefix.ReplaceAllString(r.URL.Path, "")
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Api-Version", "1.47")
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		call := r.Method + " " + path
		if name := r.URL.Query().Get("name"); name != "" {
			call += " " + name
		}
		f.calls = append(f.calls, call)
		if f.failOn != "" && strings.HasSuffix(path, f.failOn) {
			w.WriteHeader(http.StatusInternalServerError)
			fmt.Fprint(w, `{"message":"boom"}`)
			return
		}
	}
	switch {
	case path == "/_ping":
		fmt.Fprint(w, "OK")
	case path == "/info":
		fmt.Fprintf(w, `{"LoggingDriver":%q}`, f.logDriver)
	case strings.HasPrefix(path, "/images/") && f.imageMissing:
		w.WriteHeader(http.StatusNotFound)
		fmt.Fprint(w, `{"message":"no such image"}`)
	case strings.HasPrefix(path, "/images/"):
		fmt.Fprint(w, `{"Id":"sha256:1"}`)
	case path == "/containers/create":
		_ = json.NewDecoder(r.Body).Decode(&f.createBody)
		w.WriteHeader(http.StatusCreated)
		fmt.Fprint(w, `{"Id":"new"}`)
	case strings.HasSuffix(path, "/logs"):
		f.logTail = r.URL.Query().Get("tail")
	case strings.HasSuffix(path, "/json"):
		fmt.Fprintf(w, `{"Id":"c","State":{"Running":false},"Config":{"Labels":{"app":%q}}}`, map[bool]string{true: "vllm-manager", false: "postgres"}[f.managed])
	default:
		w.WriteHeader(http.StatusNoContent)
	}
}

func launchArgsForTest() startManagedServerArgs {
	return startManagedServerArgs{
		containerName:     "vllm-m-8000",
		port:              8000,
		hostBindAddr:      netip.MustParseAddr("127.0.0.1"),
		gpuFlag:           "device=0",
		closeReservedPort: func() {},
		replace:           &managedVLLMContainer{id: "old", name: "vllm-m-8000"},
	}
}

func TestReplacedContainerSurvivesFailedLaunch(t *testing.T) {
	setAside := "POST /containers/old/rename vllm-m-8000-replaced"
	restored := "POST /containers/old/rename vllm-m-8000"
	created := "POST /containers/create vllm-m-8000"
	for _, tt := range []struct {
		name   string
		failOn string
		want   []string
	}{
		{"success", "", []string{setAside, created, "POST /containers/new/start", "DELETE /containers/old"}},
		{"create fails", "/create", []string{setAside, created, restored}},
		{"start fails", "/start", []string{setAside, created, "POST /containers/new/start", "DELETE /containers/new", restored}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			docker := &fakeDocker{failOn: tt.failOn}
			docker.start(t)
			err := startManagedServerContainer(launchArgsForTest())
			if (err != nil) != (tt.failOn != "") {
				t.Fatalf("error=%v", err)
			}
			if !reflect.DeepEqual(docker.calls, tt.want) {
				t.Fatalf("calls=%q\nwant %q", docker.calls, tt.want)
			}
		})
	}
}

func TestMissingImageLeavesContainersUntouched(t *testing.T) {
	docker := &fakeDocker{imageMissing: true}
	docker.start(t)
	if err := startManagedServerContainer(launchArgsForTest()); !errors.Is(err, errVLLMImageMissing) {
		t.Fatalf("error=%v, want errVLLMImageMissing", err)
	}
	if len(docker.calls) != 0 {
		t.Fatalf("calls=%q, want none", docker.calls)
	}
}

func TestModelContainerLogsAreCapped(t *testing.T) {
	for driver, capped := range map[string]bool{"json-file": true, "local": true, "journald": false} {
		docker := &fakeDocker{logDriver: driver}
		docker.start(t)
		if err := startManagedServerContainer(launchArgsForTest()); err != nil {
			t.Fatal(err)
		}
		body, _ := json.Marshal(docker.createBody)
		if got := strings.Contains(string(body), `"max-size":"50m"`); got != capped {
			t.Fatalf("%s: capped=%t, want %t: %s", driver, got, capped, body)
		}
	}
}

func TestContainerLogsOnlyForManagedContainersAndBounded(t *testing.T) {
	docker := &fakeDocker{}
	docker.start(t)
	if _, err := GetContainerLogs("c"); !IsValidationError(err) {
		t.Fatalf("error=%v, want a validation error", err)
	}
	if chunk := <-StreamContainerLogs(t.Context(), "c"); !IsValidationError(chunk.Err) {
		t.Fatalf("stream error=%v, want a validation error", chunk.Err)
	}
	if docker.logTail != "" {
		t.Fatal("logs of an unmanaged container were read")
	}

	docker.mu.Lock()
	docker.managed = true
	docker.mu.Unlock()
	if _, err := GetContainerLogs("c"); err != nil {
		t.Fatal(err)
	}
	if docker.logTail != stoppedContainerLogLines {
		t.Fatalf("tail=%q, want %q", docker.logTail, stoppedContainerLogLines)
	}
}

func stubLaunch(t *testing.T, snapshot []managedVLLMContainer, start func(startManagedServerArgs) error, pull func() error) LaunchConfig {
	t.Helper()
	hfCache := t.TempDir()
	writeVRAMTestModel(t, hfCache, "test/m", tinyVRAMConfig(1024), 1024)
	stubGPUInfo(t, func() ([]GPUInfo, error) {
		return []GPUInfo{{ID: 0, MemoryTotal: 16 * bytesPerGiB, MemoryFree: 16 * bytesPerGiB, ComputeCapability: "9.0"}}, nil
	})
	oldSnapshot, oldStart, oldPull := snapshotManagedContainersFn, startManagedServerFn, pullVLLMImageFn
	t.Cleanup(func() {
		snapshotManagedContainersFn, startManagedServerFn, pullVLLMImageFn = oldSnapshot, oldStart, oldPull
	})
	snapshotManagedContainersFn = func() ([]managedVLLMContainer, error) { return snapshot, nil }
	startManagedServerFn = start
	pullVLLMImageFn = pull
	cfg := launchConfigForTest("test/m")
	cfg.Port, cfg.GPUIDs, cfg.MemUtil, cfg.MaxLen, cfg.HFCache, cfg.HostBindIP = freeTCPPort(t), "0", "0.9", "128", hfCache, "127.0.0.1"
	return cfg
}

func TestImagePullDoesNotHoldLaunchLock(t *testing.T) {
	starts, pulls := 0, 0
	cfg := stubLaunch(t, nil, func(startManagedServerArgs) error {
		if starts++; starts == 1 {
			return errVLLMImageMissing
		}
		return nil
	}, func() error {
		pulls++
		if !launchMu.TryLock() {
			t.Error("launchMu is held during the image pull")
			return nil
		}
		launchMu.Unlock()
		return nil
	})
	if err := StartModel(cfg); err != nil {
		t.Fatal(err)
	}
	if starts != 2 || pulls != 1 {
		t.Fatalf("starts=%d pulls=%d, want 2 and 1", starts, pulls)
	}
}

func TestStartModelReplacesOnlyStoppedContainer(t *testing.T) {
	labels := map[string]string{managedContainerLabel: "true", containerKindLabel: containerKindServer}
	old := managedVLLMContainer{id: "old", labels: labels, metadata: container.InspectResponse{Config: &container.Config{Labels: labels}}}
	var replaced *managedVLLMContainer
	launch := func(state, replaceID string) error {
		vc := old
		vc.state = state
		snapshot := []managedVLLMContainer{vc}
		cfg := stubLaunch(t, snapshot, func(args startManagedServerArgs) error { replaced = args.replace; return nil }, func() error { return nil })
		snapshot[0].name = fmt.Sprintf("vllm-m-%d", cfg.Port)
		cfg.ReplaceContainerID = replaceID
		return StartModel(cfg)
	}
	if err := launch("exited", ""); err == nil {
		t.Fatal("a launch on a reserved port succeeded without replacing")
	}
	if err := launch("running", "old"); err == nil {
		t.Fatal("a running container was replaced")
	}
	if err := launch("exited", "old"); err != nil || replaced == nil || replaced.id != "old" {
		t.Fatalf("error=%v replaced=%+v", err, replaced)
	}
}

func TestImportDocumentedDockerForms(t *testing.T) {
	const image = " vllm/vllm-openai --model a/b"
	for _, tt := range []struct {
		command string
		gpuIDs  string
		port    int
	}{
		{`docker run --gpus '"device=0,1"' -p 8000:8000` + image, "0,1", 8000},
		{`docker run -p 9000:8000` + image + ` --port 8000`, "", 9000},
		{`docker run -p 127.0.0.1:9000:8000/tcp` + image + ` --port 8000`, "", 9000},
		{`docker run -p 8000:8000 -p 9090:9090` + image + ` --port 8000`, "", 8000},
		{`docker run --network host` + image + ` --port 8000`, "", 8000},
		{`python3 -m vllm.entrypoints.openai.api_server --model a/b --port 8000`, "", 8000},
	} {
		got, err := ParseImportedCommand(tt.command)
		if err != nil {
			t.Errorf("%s: %v", tt.command, err)
			continue
		}
		if got.Fields.Model != "a/b" || got.Fields.GPUIDs != tt.gpuIDs || got.Fields.Port != tt.port {
			t.Errorf("%s: fields=%+v", tt.command, got.Fields)
		}
	}
}

func TestLatentAttentionKVCacheEstimate(t *testing.T) {
	estimate, err := readModelKVCacheEstimate([]byte(`{"model_type":"deepseek_v2","num_hidden_layers":27,"num_attention_heads":16,"num_key_value_heads":16,"hidden_size":2048,"max_position_embeddings":163840,"kv_lora_rank":512,"qk_rope_head_dim":64,"torch_dtype":"bfloat16"}`))
	if err != nil {
		t.Fatal(err)
	}
	const want = 27 * (512 + 64) * 2
	if got := estimate.fullBytesPerToken(); got != want {
		t.Fatalf("fullBytesPerToken=%d, want %d", got, want)
	}
	// Every GPU keeps a full copy, so the per-GPU size does not shrink.
	if got, err := estimate.bytesPerTokenPerGPU(4); err != nil || got != want {
		t.Fatalf("bytesPerTokenPerGPU(4)=%d err=%v, want %d", got, err, want)
	}
}
