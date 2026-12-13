package api

import "testing"

func TestDeepSeekV3MLAKVBytesPerToken(t *testing.T) {
	cfg := `{"model_type":"deepseek_v3","num_hidden_layers":61,"num_attention_heads":128,"num_key_value_heads":128,
		"hidden_size":7168,"kv_lora_rank":512,"qk_rope_head_dim":64,"qk_nope_head_dim":128,"v_head_dim":128,
		"torch_dtype":"bfloat16","max_position_embeddings":163840}`
	est, err := readModelKVCacheEstimate([]byte(cfg))
	if err != nil {
		t.Fatal(err)
	}
	got, err := est.bytesPerTokenPerGPU(8)
	if err != nil {
		t.Fatal(err)
	}
	if got != 70272 {
		t.Fatalf("bytes/token/GPU at TP=8 = %d, want 70272", got)
	}
	if one, _ := est.bytesPerTokenPerGPU(1); one != got {
		t.Fatalf("MLA cache is replicated, not sharded: TP=1 %d vs TP=8 %d", one, got)
	}
	if est.fullBytesPerToken() != 70272 {
		t.Fatalf("fullBytesPerToken=%d", est.fullBytesPerToken())
	}
}

func TestDeepSeekV4IsNotTreatedAsV3MLA(t *testing.T) {
	cfg := `{"model_type":"deepseek_v4","num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":1,
		"hidden_size":1024,"head_dim":512,"kv_lora_rank":512,"compress_ratios":[1,4]}`
	est, err := readModelKVCacheEstimate([]byte(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if est.MLALatentDim != 0 {
		t.Fatalf("MLALatentDim=%d, want 0 for DeepSeek-V4", est.MLALatentDim)
	}
}
