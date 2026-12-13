package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// auditMaxFieldBytes caps each stored Summary and string Params value.
	auditMaxFieldBytes = 1 << 10
	// auditMaxLineBytes is the longest audit line the reader will parse;
	// longer lines are skipped.
	auditMaxLineBytes = 1 << 20
)

var (
	// auditRotateBytes is the size at which audit.log is rotated to
	// audit.log.1 (one old file is kept). A var so tests can lower it.
	auditRotateBytes int64 = 10 << 20
	auditWriteMu     sync.Mutex
)

func truncateAuditString(value string) string {
	if len(value) <= auditMaxFieldBytes {
		return value
	}
	cut := auditMaxFieldBytes
	for cut > 0 && !utf8RuneStart(value[cut]) {
		cut--
	}
	return value[:cut] + "...(truncated)"
}

func utf8RuneStart(b byte) bool { return b&0xC0 != 0x80 }

type auditEvent struct {
	Timestamp     time.Time              `json:"timestamp"`
	Action        string                 `json:"action"`
	Result        string                 `json:"result"`
	Actor         string                 `json:"actor"`
	Summary       string                 `json:"summary"`
	Model         string                 `json:"model,omitempty"`
	Port          int                    `json:"port,omitempty"`
	ContainerID   string                 `json:"container_id,omitempty"`
	ContainerName string                 `json:"container_name,omitempty"`
	Username      string                 `json:"username,omitempty"`
	Params        map[string]interface{} `json:"params,omitempty"`
	Error         string                 `json:"error,omitempty"`
}

func appendAuditEvent(event auditEvent) {
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now().UTC()
	}
	event.Action = strings.TrimSpace(event.Action)
	event.Result = strings.TrimSpace(event.Result)
	if event.Actor == "" {
		event.Actor = "dashboard"
	}
	event.Params = sanitizeAuditParams(event.Params)
	event.Summary = truncateAuditString(event.Summary)
	event.Error = truncateAuditString(redactSensitive(event.Error))
	for key, value := range event.Params {
		if text, ok := value.(string); ok {
			event.Params[key] = truncateAuditString(text)
		}
	}

	data, err := json.Marshal(event)
	if err != nil {
		log.Printf("[AUDIT] failed to marshal event %q: %v", event.Action, err)
		return
	}
	path := auditLogFilePath()
	if err := ensureRuntimeDir(path, 0o750); err != nil {
		log.Printf("[AUDIT] failed to prepare audit directory: %v", err)
		return
	}
	auditWriteMu.Lock()
	defer auditWriteMu.Unlock()
	if info, err := os.Stat(path); err == nil && info.Size() >= auditRotateBytes {
		if err := os.Rename(path, path+".1"); err != nil {
			log.Printf("[AUDIT] failed to rotate %s: %v", path, err)
		}
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		log.Printf("[AUDIT] failed to open %s: %v", path, err)
		return
	}
	defer file.Close()
	if _, err := file.Write(append(data, '\n')); err != nil {
		log.Printf("[AUDIT] failed to write %s: %v", path, err)
		return
	}
	log.Printf("[AUDIT] action=%s result=%s actor=%s summary=%q", event.Action, event.Result, event.Actor, event.Summary)
}

// readAuditEvents returns up to limit of the most recent events, newest
// first, reading the rotated file and then the current one. Only the last
// limit events are kept in memory while scanning; lines that are too long or
// not valid JSON are skipped and counted.
func readAuditEvents(limit int) ([]auditEvent, error) {
	if limit <= 0 || limit > 1000 {
		limit = 200
	}
	ring := make([]auditEvent, 0, limit)
	next := 0
	skipped := 0
	add := func(event auditEvent) {
		if len(ring) < limit {
			ring = append(ring, event)
			return
		}
		ring[next] = event
		next = (next + 1) % limit
	}
	path := auditLogFilePath()
	for _, name := range []string{path + ".1", path} {
		n, err := scanAuditFile(name, add)
		skipped += n
		if err != nil {
			return nil, err
		}
	}
	if skipped > 0 {
		log.Printf("[AUDIT] skipped %d unreadable audit log line(s)", skipped)
	}
	// Unroll the ring oldest-first, then reverse to newest-first.
	events := make([]auditEvent, 0, len(ring))
	events = append(events, ring[next:]...)
	events = append(events, ring[:next]...)
	for i, j := 0, len(events)-1; i < j; i, j = i+1, j-1 {
		events[i], events[j] = events[j], events[i]
	}
	return events, nil
}

func scanAuditFile(name string, add func(auditEvent)) (int, error) {
	file, err := os.Open(name)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil
		}
		return 0, err
	}
	defer file.Close()

	skipped := 0
	reader := bufio.NewReaderSize(file, 64<<10)
	var line []byte
	tooLong := false
	for {
		chunk, err := reader.ReadSlice('\n')
		if !tooLong {
			if len(line)+len(chunk) > auditMaxLineBytes {
				tooLong = true
				line = line[:0]
			} else {
				line = append(line, chunk...)
			}
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		if err != nil && !errors.Is(err, io.EOF) {
			return skipped, err
		}
		if tooLong {
			skipped++
		} else if trimmed := bytes.TrimSpace(line); len(trimmed) > 0 {
			var event auditEvent
			if json.Unmarshal(trimmed, &event) == nil {
				add(event)
			} else {
				skipped++
			}
		}
		line = line[:0]
		tooLong = false
		if errors.Is(err, io.EOF) {
			return skipped, nil
		}
	}
}

func sanitizeAuditParams(params map[string]interface{}) map[string]interface{} {
	if len(params) == 0 {
		return nil
	}
	cleaned := make(map[string]interface{}, len(params))
	for key, value := range params {
		if isSecretAuditParamKey(key) {
			continue
		}
		cleaned[key] = value
	}
	if len(cleaned) == 0 {
		return nil
	}
	return cleaned
}

func isSecretAuditParamKey(key string) bool {
	return strings.Contains(key, "api_key") ||
		key == "token" ||
		strings.HasSuffix(key, "_token") ||
		strings.Contains(key, "secret") ||
		strings.Contains(key, "password")
}

func auditLaunchParams(req startModelRequest, exposure string, bindIP string) map[string]interface{} {
	data, err := json.Marshal(req)
	if err != nil {
		return map[string]interface{}{}
	}
	params := map[string]interface{}{}
	if err := json.Unmarshal(data, &params); err != nil {
		return map[string]interface{}{}
	}
	params["speculative_config_set"] = strings.TrimSpace(req.SpeculativeConfig) != ""
	params["bind_ip"] = bindIP
	params["exposure"] = exposure
	params["use_custom_server_api_key"] = strings.TrimSpace(req.ServerAPIKey) != ""
	delete(params, "speculative_config")
	return params
}

func auditedServerAPIKeyDeletes(names []string) {
	seen := make(map[string]bool, len(names))
	for _, name := range names {
		name = strings.TrimSpace(name)
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		appendAuditEvent(auditEvent{
			Action:        "server_api_key_deleted",
			Result:        "success",
			ContainerName: name,
			Summary:       "Deleted per-server API key for " + name,
		})
	}
}

func parseAuditLimit(raw string) int {
	limit, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil {
		return 200
	}
	return limit
}
