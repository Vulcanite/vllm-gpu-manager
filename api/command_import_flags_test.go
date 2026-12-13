package api

import (
	"slices"
	"testing"
)

func TestParseDockerRunSkipsValuesOfUnknownFlags(t *testing.T) {
	got, err := ParseImportedCommand("docker run --cpus 8 --gpus all -p 8000:8000 vllm/vllm-openai --model X")
	if err != nil {
		t.Fatal(err)
	}
	if got.Image != "vllm/vllm-openai" || got.Fields.Model != "X" || got.Fields.Port != 8000 || got.Fields.GPUIDs != "all" {
		t.Fatalf("got image=%q model=%q port=%d gpus=%q", got.Image, got.Fields.Model, got.Fields.Port, got.Fields.GPUIDs)
	}
	if !slices.Contains(got.Unsupported, "--cpus 8") {
		t.Fatalf("Unsupported=%v, want --cpus 8", got.Unsupported)
	}

	got, err = ParseImportedCommand("docker run --some-new-flag value --gpus all vllm/vllm-openai --model X")
	if err != nil {
		t.Fatal(err)
	}
	if got.Image != "vllm/vllm-openai" || !slices.Contains(got.Unsupported, "--some-new-flag value") {
		t.Fatalf("image=%q unsupported=%v", got.Image, got.Unsupported)
	}

	got, err = ParseImportedCommand("docker run -m 32g --net host vllm/vllm-openai:v0.23.0 --model X")
	if err != nil {
		t.Fatal(err)
	}
	if got.Image != "vllm/vllm-openai:v0.23.0" {
		t.Fatalf("image=%q", got.Image)
	}
}
