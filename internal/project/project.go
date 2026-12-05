package project

import (
	"os"
	"path/filepath"
)

const (
	Name     = "neuralmygo"
	Version  = "0.1.0"
	Launcher = "neuralmygo"
)

// PortableDir returns the project root directory and true if running in a
// portable/dev workspace (e.g., mygo.json or a .portable marker exists in the
// working directory or alongside the executable).
func PortableDir() (string, bool) {
	if cwd, err := os.Getwd(); err == nil {
		if isPortableRoot(cwd) {
			return cwd, true
		}
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		if isPortableRoot(dir) {
			return dir, true
		}
	}
	return "", false
}

func isPortableRoot(dir string) bool {
	for _, marker := range []string{"mygo.json", ".portable"} {
		if info, err := os.Stat(filepath.Join(dir, marker)); err == nil && !info.IsDir() {
			return true
		}
	}
	return false
}
