package api

import "testing"

func TestMaxModelLenIgnoresSlidingWindow(t *testing.T) {
	cfg := `{"model_type":"gemma3","max_position_embeddings":131072,
		"text_config":{"sliding_window":1024,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"hidden_size":1024,"head_dim":128}}`
	est, err := readModelKVCacheEstimate([]byte(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if est.DefaultMaxModelLen != 131072 {
		t.Fatalf("DefaultMaxModelLen=%d, want 131072", est.DefaultMaxModelLen)
	}

	only := `{"sliding_window":4096,"num_hidden_layers":4,"num_attention_heads":8,"hidden_size":1024}`
	est, err = readModelKVCacheEstimate([]byte(only))
	if err != nil {
		t.Fatal(err)
	}
	if est.DefaultMaxModelLen != 0 {
		t.Fatalf("DefaultMaxModelLen=%d, want 0 (unknown)", est.DefaultMaxModelLen)
	}
}

func TestMaxModelLenPrefersRootMaxPositionOverTextConfigFallback(t *testing.T) {
	cfg := `{"max_position_embeddings":65536,
		"text_config":{"seq_length":2048,"num_hidden_layers":4,"num_attention_heads":8,"hidden_size":1024}}`
	est, err := readModelKVCacheEstimate([]byte(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if est.DefaultMaxModelLen != 65536 {
		t.Fatalf("DefaultMaxModelLen=%d, want 65536", est.DefaultMaxModelLen)
	}
}
