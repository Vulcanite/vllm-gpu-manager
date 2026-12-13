package main

import (
	"fmt"
	"strings"

	"github.com/spf13/cobra"
)

var (
	// operationalPreflight is the full doctor run, used once at dashboard
	// startup. It may pull an image and start a GPU probe container.
	operationalPreflight = strictOperationalPreflight
	// commandPreflight is the light check run before gpu/model/cache CLI
	// commands: the Docker API answers and, for GPU commands, nvidia-smi
	// runs. It never creates containers.
	commandPreflight   = lightCommandPreflight
	runDoctorReport    = runDoctor
	preflightNvidiaSMI = func() error {
		_, err := doctorNvidiaInfo()
		return err
	}
)

func lightCommandPreflight(needsGPU bool) error {
	if err := doctorCheckDockerAPI(); err != nil {
		return fmt.Errorf("prerequisite check failed: %v; run `vllm-manager doctor` for details", err)
	}
	if needsGPU {
		if err := preflightNvidiaSMI(); err != nil {
			return fmt.Errorf("prerequisite check failed: %v; run `vllm-manager doctor` for details", err)
		}
	}
	return nil
}

// commandNeedsGPU reports whether a CLI command uses the GPUs directly.
func commandNeedsGPU(cmd *cobra.Command) bool {
	parts := strings.Fields(cmd.CommandPath())
	if len(parts) < 2 {
		return false
	}
	if parts[1] == "gpu" {
		return true
	}
	return parts[1] == "model" && len(parts) > 2 && (parts[2] == "start" || parts[2] == "restart")
}

func strictOperationalPreflight() error {
	report := runDoctorReport()
	if report.OK {
		return nil
	}
	var failures []string
	for _, check := range report.Checks {
		if check.Require && check.Status == doctorFail {
			failures = append(failures, fmt.Sprintf("%s: %s", check.Name, check.Detail))
		}
	}
	return fmt.Errorf("prerequisite check failed: %s; run `vllm-manager doctor` for details", strings.Join(failures, "; "))
}

func commandRequiresOperationalPreflight(cmd *cobra.Command) bool {
	if cmd == nil || cmd.HasSubCommands() {
		return false
	}
	parts := strings.Fields(cmd.CommandPath())
	if len(parts) < 2 {
		return false
	}
	switch parts[1] {
	case "gpu", "model", "cache":
		return true
	default:
		return false
	}
}
