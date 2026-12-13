package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeDockerContainer is the subset of a container the fake daemon serves.
type fakeDockerContainer struct {
	ID      string
	Name    string
	State   string
	Labels  map[string]string
	Env     []string
	Cmd     []string
	Created time.Time
}

// fakeDocker is a minimal Docker Engine API served over HTTP so tests can
// drive code that talks to Docker through the real moby client. Point the
// client at it with DOCKER_HOST (see newFakeDocker).
type fakeDocker struct {
	mu         sync.Mutex
	containers map[string]*fakeDockerContainer
	calls      []string
	nextID     int

	// Hooks; nil means default behaviour.
	startErr     func(id string) (int, string)
	pullDelay    time.Duration
	pullHook     func()
	imageMissing bool
	logsBody     string
}

var fakeDockerVersionPrefix = regexp.MustCompile(`^/v[0-9.]+`)

func newFakeDocker(t *testing.T) *fakeDocker {
	t.Helper()
	fd := &fakeDocker{containers: map[string]*fakeDockerContainer{}}
	srv := httptest.NewServer(http.HandlerFunc(fd.serve))
	t.Cleanup(srv.Close)
	t.Setenv("DOCKER_HOST", "tcp://"+strings.TrimPrefix(srv.URL, "http://"))
	t.Setenv("DOCKER_API_VERSION", "")
	t.Setenv("DOCKER_TLS_VERIFY", "")
	t.Setenv("DOCKER_CERT_PATH", "")
	return fd
}

func (fd *fakeDocker) add(c fakeDockerContainer) {
	fd.mu.Lock()
	defer fd.mu.Unlock()
	if c.Created.IsZero() {
		c.Created = time.Now()
	}
	fd.containers[c.ID] = &c
}

func (fd *fakeDocker) called(prefix string) []string {
	fd.mu.Lock()
	defer fd.mu.Unlock()
	var out []string
	for _, c := range fd.calls {
		if strings.HasPrefix(c, prefix) {
			out = append(out, c)
		}
	}
	return out
}

func (fd *fakeDocker) lookup(ref string) *fakeDockerContainer {
	if c, ok := fd.containers[ref]; ok {
		return c
	}
	for _, c := range fd.containers {
		if c.Name == ref || strings.HasPrefix(c.ID, ref) {
			return c
		}
	}
	return nil
}

func writeFakeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (fd *fakeDocker) serve(w http.ResponseWriter, r *http.Request) {
	path := fakeDockerVersionPrefix.ReplaceAllString(r.URL.Path, "")
	w.Header().Set("Api-Version", "1.47")
	if path == "/_ping" {
		w.Header().Set("Content-Type", "text/plain")
		_, _ = w.Write([]byte("OK"))
		return
	}
	fd.mu.Lock()
	fd.calls = append(fd.calls, r.Method+" "+path)
	fd.mu.Unlock()

	parts := strings.Split(strings.Trim(path, "/"), "/")
	switch {
	case r.Method == http.MethodGet && path == "/containers/json":
		fd.mu.Lock()
		var items []map[string]any
		for _, c := range fd.containers {
			items = append(items, map[string]any{"Id": c.ID, "Names": []string{"/" + c.Name}, "State": c.State, "Labels": c.Labels, "Created": c.Created.Unix()})
		}
		fd.mu.Unlock()
		if items == nil {
			items = []map[string]any{}
		}
		writeFakeJSON(w, 200, items)
	case r.Method == http.MethodPost && path == "/containers/create":
		var body struct {
			Image  string
			Env    []string
			Cmd    []string
			Labels map[string]string
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		fd.mu.Lock()
		fd.nextID++
		id := fmt.Sprintf("%064d", fd.nextID)
		fd.containers[id] = &fakeDockerContainer{ID: id, Name: r.URL.Query().Get("name"), State: "created", Labels: body.Labels, Env: body.Env, Cmd: body.Cmd, Created: time.Now()}
		fd.mu.Unlock()
		writeFakeJSON(w, 201, map[string]any{"Id": id, "Warnings": []string{}})
	case len(parts) == 3 && parts[0] == "containers" && parts[2] == "json" && r.Method == http.MethodGet:
		fd.mu.Lock()
		c := fd.lookup(parts[1])
		fd.mu.Unlock()
		if c == nil {
			writeFakeJSON(w, 404, map[string]string{"message": "No such container: " + parts[1]})
			return
		}
		writeFakeJSON(w, 200, map[string]any{
			"Id": c.ID, "Name": "/" + c.Name, "Created": c.Created.Format(time.RFC3339Nano),
			"State":  map[string]any{"Status": c.State, "Running": c.State == "running"},
			"Config": map[string]any{"Labels": c.Labels, "Env": c.Env, "Cmd": c.Cmd},
		})
	case len(parts) == 3 && parts[0] == "containers" && parts[2] == "start":
		if fd.startErr != nil {
			if status, msg := fd.startErr(parts[1]); status != 0 {
				writeFakeJSON(w, status, map[string]string{"message": msg})
				return
			}
		}
		fd.mu.Lock()
		if c := fd.lookup(parts[1]); c != nil {
			c.State = "running"
		}
		fd.mu.Unlock()
		w.WriteHeader(204)
	case len(parts) == 3 && parts[0] == "containers" && parts[2] == "logs":
		w.Header().Set("Content-Type", "application/vnd.docker.raw-stream")
		_, _ = w.Write([]byte(fd.logsBody))
	case len(parts) == 2 && parts[0] == "containers" && r.Method == http.MethodDelete:
		fd.mu.Lock()
		c := fd.lookup(parts[1])
		if c != nil {
			delete(fd.containers, c.ID)
		}
		fd.mu.Unlock()
		if c == nil {
			writeFakeJSON(w, 404, map[string]string{"message": "No such container"})
			return
		}
		w.WriteHeader(204)
	case len(parts) >= 2 && parts[0] == "images" && parts[len(parts)-1] == "json":
		if fd.imageMissing {
			writeFakeJSON(w, 404, map[string]string{"message": "No such image"})
			return
		}
		writeFakeJSON(w, 200, map[string]any{"Id": "sha256:fake"})
	case path == "/images/create":
		if fd.pullHook != nil {
			fd.pullHook()
		}
		time.Sleep(fd.pullDelay)
		fd.mu.Lock()
		fd.imageMissing = false
		fd.mu.Unlock()
		writeFakeJSON(w, 200, map[string]string{"status": "done"})
	default:
		writeFakeJSON(w, 404, map[string]string{"message": "fake docker: unhandled " + r.Method + " " + path})
	}
}
