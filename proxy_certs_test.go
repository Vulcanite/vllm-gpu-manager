package main

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestEnsureCertsWritesPrivateKeyOwnerOnly(t *testing.T) {
	// A permissive umask must not leave the key readable, even briefly.
	old := syscall.Umask(0)
	defer syscall.Umask(old)

	dir := t.TempDir()
	certFile := filepath.Join(dir, "server.crt")
	keyFile := filepath.Join(dir, "server.key")
	// A pre-existing world-readable key (e.g. from an older version) is
	// tightened when the pair is regenerated.
	if err := os.WriteFile(keyFile, []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := ensureCerts(certFile, keyFile); err != nil {
		t.Fatalf("ensureCerts: %v", err)
	}
	for path, want := range map[string]os.FileMode{certFile: 0o644, keyFile: 0o600} {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := info.Mode().Perm(); got != want {
			t.Fatalf("%s mode=%v, want %v", filepath.Base(path), got, want)
		}
	}
	if subject, err := readCertSubject(certFile); err != nil || subject != "vLLM GPU Manager" {
		t.Fatalf("certificate subject=%q err=%v", subject, err)
	}
}
