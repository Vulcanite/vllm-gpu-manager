package api

import "testing"

func TestTPHeadsCompatible(t *testing.T) {
	cases := []struct {
		attn, kv, tp int
		ok           bool
	}{
		{32, 4, 8, true},  // KV heads replicated 2x
		{32, 4, 6, false}, // 6 is neither a divisor nor a multiple of 4
		{32, 8, 4, true},  // KV heads sharded 2 per rank
		{28, 4, 8, false}, // attention heads not divisible
		{32, 8, 8, true},
		{40, 8, 5, false}, // KV 8 not divisible by 5
		{64, 1, 8, true},  // MQA, replicated
	}
	for _, tc := range cases {
		err := tpHeadsCompatible(tc.attn, tc.kv, tc.tp)
		if (err == nil) != tc.ok {
			t.Errorf("tpHeadsCompatible(attn=%d, kv=%d, tp=%d) error=%v, want ok=%v", tc.attn, tc.kv, tc.tp, err, tc.ok)
		}
	}
}

func TestTPHeadsCompatibleDeepSeekV4Exemption(t *testing.T) {
	est := modelKVCacheEstimate{KeyValueHeads: 1, ModelType: "deepseek_v4"}
	if err := est.tpHeadsCompatible(64, 3); err == nil {
		t.Fatal("attention heads must still be checked for DeepSeek-V4")
	}
	est.KeyValueHeads = 3
	if err := est.tpHeadsCompatible(64, 8); err != nil {
		t.Fatalf("KV part should be exempt for DeepSeek-V4: %v", err)
	}
}

func TestKVBytesPerGPUReplicatesKVHeads(t *testing.T) {
	est := modelKVCacheEstimate{Layers: 48, AttentionHeads: 32, KeyValueHeads: 4, HeadDim: 128, DTypeBytes: 2}
	at4, _ := est.bytesPerTokenPerGPU(4)
	at8, _ := est.bytesPerTokenPerGPU(8)
	if at4 != at8 {
		t.Fatalf("with 4 KV heads, TP=4 and TP=8 both hold 1 KV head per GPU: got %d vs %d", at4, at8)
	}
}

func TestBestFitProposesTP8ForFourKVHeads(t *testing.T) {
	req := testFitRequest()
	m := sizingModel{
		Weights:        110 * bytesPerGiB,
		KV:             modelKVCacheEstimate{Layers: 48, AttentionHeads: 32, KeyValueHeads: 4, HeadDim: 128, DTypeBytes: 2, DefaultMaxModelLen: 40960, ModelType: "qwen3_moe"},
		AttentionHeads: 32,
	}
	var gpus []GPUInfo
	for i := 0; i < 8; i++ {
		gpus = append(gpus, testGPU(i, 24))
	}
	r := planBestFit(req, m, gpus, nil)
	if r.Proposal == nil || len(r.Proposal.GPUIDs) != 8 {
		t.Fatalf("want a TP=8 proposal for a 4-KV-head model on 8x24GiB, got %+v", r)
	}
}
