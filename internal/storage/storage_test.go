package storage

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSettingsAndReset(t *testing.T) {
	dir := t.TempDir()
	p := NewPaths(dir)

	// Missing settings file falls back to defaults.
	s := p.LoadSettings()
	if !s.CheckUpdates || s.Language != "en" || !s.Hints {
		t.Fatalf("unexpected default settings: %+v", s)
	}

	// Save custom settings and reload.
	s.Assistant = true
	s.SkippedVersion = "0.2.0"
	if err := p.SaveSettings(s); err != nil {
		t.Fatalf("SaveSettings: %v", err)
	}
	loaded := p.LoadSettings()
	if !loaded.Assistant || loaded.SkippedVersion != "0.2.0" {
		t.Fatalf("reloaded settings mismatch: %+v", loaded)
	}

	// Create dummy model, chart, and photo files.
	if err := os.MkdirAll(p.ChartsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(p.PhotosDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p.ModelFile, []byte("model"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p.ChartsDir, "loss.png"), []byte("png"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p.MNISTFile, []byte("mnist"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Reset without photos keeps PhotosDir and SettingsFile.
	if err := p.Reset(false); err != nil {
		t.Fatalf("Reset(false): %v", err)
	}
	if _, err := os.Stat(p.ModelFile); !os.IsNotExist(err) {
		t.Fatalf("expected ModelFile to be deleted")
	}
	if _, err := os.Stat(p.ChartsDir); !os.IsNotExist(err) {
		t.Fatalf("expected ChartsDir to be deleted")
	}
	if _, err := os.Stat(p.MNISTFile); err != nil {
		t.Fatalf("expected MNISTFile to remain: %v", err)
	}
	if _, err := os.Stat(p.SettingsFile); err != nil {
		t.Fatalf("expected SettingsFile to remain: %v", err)
	}

	// Reset with photos deletes PhotosDir, still keeps SettingsFile.
	if err := p.Reset(true); err != nil {
		t.Fatalf("Reset(true): %v", err)
	}
	if _, err := os.Stat(p.PhotosDir); !os.IsNotExist(err) {
		t.Fatalf("expected PhotosDir to be deleted")
	}
	if _, err := os.Stat(p.SettingsFile); err != nil {
		t.Fatalf("expected SettingsFile to remain after full reset: %v", err)
	}
}
