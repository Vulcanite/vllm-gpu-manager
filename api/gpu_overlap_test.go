package api

import "testing"

func TestCheckGPUOverlapLeavesHostReserve(t *testing.T) {
	running := []ActiveModel{{State: "running", MemUtil: "0.5", GPUIDs: "0"}}
	if err := checkGPUOverlap(running, []int{0}, 1, 0.5); err == nil {
		t.Fatal("0.5 + 0.5 on one GPU should be rejected (leaves no host reserve)")
	}
	running[0].MemUtil = "0.45"
	if err := checkGPUOverlap(running, []int{0}, 1, 0.45); err != nil {
		t.Fatalf("0.45 + 0.45 should fit: %v", err)
	}
}

func TestCheckGPUOverlapCountsPausedAndRestarting(t *testing.T) {
	for _, state := range []string{"paused", "restarting"} {
		active := []ActiveModel{{State: state, MemUtil: "0.9", GPUIDs: "0"}}
		if err := checkGPUOverlap(active, []int{0}, 1, 0.5); err == nil {
			t.Errorf("%s container's GPU commitment was ignored", state)
		}
	}
	exited := []ActiveModel{{State: "exited", MemUtil: "0.9", GPUIDs: "0"}}
	if err := checkGPUOverlap(exited, []int{0}, 1, 0.5); err != nil {
		t.Errorf("exited container should not occupy its GPU: %v", err)
	}
}
