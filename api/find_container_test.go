package api

import "testing"

func TestFindManagedContainer(t *testing.T) {
	containers := []managedVLLMContainer{
		{id: "abcdef012345aaaa", name: "vllm-one-8000"},
		{id: "abcdef012345bbbb", name: "vllm-two-8001"},
		{id: "fedcba987654cccc", name: "vllm-three-8002"},
	}
	cases := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{"", "", false},
		{"a", "", false},
		{"abcdef01234", "", false},  // 11 chars: too short for a prefix
		{"abcdef012345", "", true},  // 12 chars, ambiguous
		{"fedcba987654", "fedcba987654cccc", false},
		{"abcdef012345bbbb", "abcdef012345bbbb", false},
		{"vllm-one-8000", "abcdef012345aaaa", false},
	}
	for _, tc := range cases {
		vc, ok, err := findManagedContainer(containers, tc.in)
		if (err != nil) != tc.wantErr {
			t.Errorf("%q: err=%v, wantErr=%v", tc.in, err, tc.wantErr)
			continue
		}
		got := ""
		if ok {
			got = vc.id
		}
		if got != tc.want {
			t.Errorf("%q: got %q, want %q", tc.in, got, tc.want)
		}
	}
}
