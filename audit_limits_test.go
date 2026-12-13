package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestReadAuditEventsSkipsOverlongLine(t *testing.T) {
	t.Chdir(t.TempDir())
	long, _ := json.Marshal(auditEvent{Action: "huge", Summary: strings.Repeat("x", 70<<10)})
	normal, _ := json.Marshal(auditEvent{Action: "normal", Result: "success"})
	if err := os.WriteFile(auditLogFilePath(), append(append(long, '\n'), append(normal, '\n')...), 0o600); err != nil {
		t.Fatal(err)
	}
	events, err := readAuditEvents(10)
	if err != nil {
		t.Fatalf("readAuditEvents() error=%v", err)
	}
	if len(events) == 0 || events[0].Action != "normal" {
		t.Fatalf("events=%+v, want the normal event first", events)
	}

	tooLong := `{"action":"x","summary":"` + strings.Repeat("y", auditMaxLineBytes+10) + `"}`
	if err := os.WriteFile(auditLogFilePath(), []byte(tooLong+"\n"+string(normal)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	events, err = readAuditEvents(10)
	if err != nil || len(events) != 1 || events[0].Action != "normal" {
		t.Fatalf("events=%+v err=%v, want only the normal event", events, err)
	}
}

func TestAppendAuditEventCapsFieldsRedactsAndRotates(t *testing.T) {
	t.Chdir(t.TempDir())
	previous := auditRotateBytes
	t.Cleanup(func() { auditRotateBytes = previous })
	auditRotateBytes = 2048

	appendAuditEvent(auditEvent{Action: "a", Summary: strings.Repeat("s", 5000), Params: map[string]interface{}{"note": strings.Repeat("p", 5000)}, Error: "failed: HF_TOKEN=hf_secretvalue"})
	events, err := readAuditEvents(10)
	if err != nil || len(events) != 1 {
		t.Fatalf("events=%v err=%v", events, err)
	}
	if len(events[0].Summary) > auditMaxFieldBytes+32 || len(events[0].Params["note"].(string)) > auditMaxFieldBytes+32 {
		t.Fatal("audit fields were not capped")
	}
	if strings.Contains(events[0].Error, "hf_secretvalue") {
		t.Fatalf("Error not redacted: %q", events[0].Error)
	}

	appendAuditEvent(auditEvent{Action: "b"})
	if _, err := os.Stat(auditLogFilePath() + ".1"); err != nil {
		t.Fatalf("audit log was not rotated: %v", err)
	}
	events, _ = readAuditEvents(10)
	if len(events) != 2 || events[0].Action != "b" || events[1].Action != "a" {
		t.Fatalf("events across rotation=%+v", events)
	}
}

func TestReadAuditEventsKeepsOnlyLastN(t *testing.T) {
	t.Chdir(t.TempDir())
	for _, a := range []string{"1", "2", "3", "4", "5"} {
		appendAuditEvent(auditEvent{Action: a})
	}
	events, err := readAuditEvents(2)
	if err != nil || len(events) != 2 || events[0].Action != "5" || events[1].Action != "4" {
		t.Fatalf("events=%+v err=%v", events, err)
	}
}
