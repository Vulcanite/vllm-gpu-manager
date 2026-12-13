package api

import "testing"

func TestCPUOffloadRejectsOverflowingValues(t *testing.T) {
	for _, v := range []string{"3435973837", "1048577"} {
		if _, err := normalizeCPUOffloadGB(v); err == nil {
			t.Errorf("normalizeCPUOffloadGB(%q) accepted an out-of-range value", v)
		}
	}
	if got, err := normalizeCPUOffloadGB("1048576"); err != nil || got != 1048576 {
		t.Fatalf("cap value rejected: %d %v", got, err)
	}
	// Even if a caller bypasses normalization, the arithmetic must not wrap.
	if _, err := requiredCPUOffloadRAMBytes(3435973837, 1); err == nil {
		t.Fatal("requiredCPUOffloadRAMBytes overflow was not detected")
	}
	if err := validateCPUOffloadRAM(3435973837, 1, SystemRAM{Free: 512 << 20}); err == nil {
		t.Fatal("validateCPUOffloadRAM accepted the overflowing request")
	}
}

func TestRequiredCPUOffloadRAMBytes(t *testing.T) {
	got, err := requiredCPUOffloadRAMBytes(64, 8)
	if err != nil {
		t.Fatal(err)
	}
	want := uint64(64*8) * bytesPerGiB * 5 / 4
	if got != want {
		t.Fatalf("got %d, want %d (640 GiB)", got, want)
	}
}
