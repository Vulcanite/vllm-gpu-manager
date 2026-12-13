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

func TestMaxModelLenAppliesRoPEScaling(t *testing.T) {
	base := `"num_hidden_layers":4,"num_attention_heads":8,"hidden_size":1024`
	cases := []struct {
		name string
		cfg  string
		want int
	}{
		{"yarn", `{"model_type":"qwen3",` + base + `,"max_position_embeddings":32768,"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}`, 131072},
		{"yarn legacy type key", `{"model_type":"qwen2",` + base + `,"max_position_embeddings":32768,"rope_scaling":{"type":"yarn","factor":4,"original_max_position_embeddings":32768}}`, 131072},
		{"dynamic", `{"model_type":"llama",` + base + `,"max_position_embeddings":4096,"rope_scaling":{"type":"dynamic","factor":2.0}}`, 8192},
		{"llama3 not scaled", `{"model_type":"llama",` + base + `,"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8.0,"original_max_position_embeddings":8192}}`, 131072},
		{"gemma3 already scaled", `{"model_type":"gemma3",` + base + `,"max_position_embeddings":131072,"rope_scaling":{"rope_type":"linear","factor":8.0}}`, 131072},
		{"default has no factor", `{"model_type":"x",` + base + `,"max_position_embeddings":4096,"rope_parameters":{"rope_type":"default","rope_theta":10000}}`, 4096},
		{"nested v5 parameters", `{"model_type":"x",` + base + `,"max_position_embeddings":8192,"rope_parameters":{"full_attention":{"rope_type":"linear","factor":2.0},"sliding_attention":{"rope_type":"default"}}}`, 16384},
	}
	for _, tc := range cases {
		est, err := readModelKVCacheEstimate([]byte(tc.cfg))
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if est.DefaultMaxModelLen != tc.want {
			t.Errorf("%s: DefaultMaxModelLen=%d, want %d", tc.name, est.DefaultMaxModelLen, tc.want)
		}
	}
}
