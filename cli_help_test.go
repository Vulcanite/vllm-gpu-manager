package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestRootHelpDocumentsDashboardSecurityFlags(t *testing.T) {
	var out bytes.Buffer
	cmd := newCLICommand(&out, &out)
	cmd.SetArgs([]string{"--help"})
	if err := cmd.Execute(); err != nil {
		t.Fatalf("--help: %v", err)
	}
	help := out.String()
	for _, want := range []string{"--insecure-no-auth", "certs/server.crt"} {
		if !strings.Contains(help, want) {
			t.Fatalf("root --help lacks %q:\n%s", want, help)
		}
	}
}
