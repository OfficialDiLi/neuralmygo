package storage

import (
	"encoding/json"
	"os"
	"path/filepath"

	"neuralmygo/internal/project"
)

// Paths holds all filesystem locations used by neuralmygo.
type Paths struct {
	DataDir      string
	PhotosDir    string
	MNISTFile    string
	ModelFile    string
	ChartsDir    string
	SettingsFile string
}

// NewPaths constructs a Paths layout rooted at dataDir.
func NewPaths(dataDir string) Paths {
	photosDir := filepath.Join(dataDir, "photos")
	return Paths{
		DataDir:      dataDir,
		PhotosDir:    photosDir,
		MNISTFile:    filepath.Join(photosDir, "mnist.npz"),
		ModelFile:    filepath.Join(dataDir, "model.npz"),
		ChartsDir:    filepath.Join(dataDir, "charts"),
		SettingsFile: filepath.Join(dataDir, "settings.json"),
	}
}

// DefaultPaths returns the application's data paths (portable dir if detected,
// otherwise the OS user data/config directory).
func DefaultPaths() Paths {
	if root, ok := project.PortableDir(); ok {
		return NewPaths(filepath.Join(root, "data"))
	}
	base, err := os.UserConfigDir()
	if err != nil || base == "" {
		home, _ := os.UserHomeDir()
		base = filepath.Join(home, ".local", "share")
	}
	return NewPaths(filepath.Join(base, project.Name))
}

// Settings mirrors data/settings.json.
type Settings struct {
	CheckUpdates   bool   `json:"check_updates"`
	SkippedVersion string `json:"skipped_version"`
	Language       string `json:"language"`
	Assistant      bool   `json:"assistant"`
	Hints          bool   `json:"hints"`
}

// DefaultSettings returns the default application preferences.
func DefaultSettings() Settings {
	return Settings{
		CheckUpdates:   true,
		SkippedVersion: "",
		Language:       "en",
		Assistant:      false,
		Hints:          true,
	}
}

// LoadSettings reads settings.json, falling back to DefaultSettings on missing or invalid files.
func (p Paths) LoadSettings() Settings {
	s := DefaultSettings()
	raw, err := os.ReadFile(p.SettingsFile)
	if err != nil {
		return s
	}
	_ = json.Unmarshal(raw, &s)
	return s
}

// SaveSettings writes settings.json atomically.
func (p Paths) SaveSettings(s Settings) error {
	if err := os.MkdirAll(p.DataDir, 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p.SettingsFile, raw, 0o644)
}

// ToDelete returns the existing files/directories that Reset would remove.
func (p Paths) ToDelete(includePhotos bool) []string {
	candidates := []string{p.ModelFile, p.ChartsDir}
	if includePhotos {
		candidates = append(candidates, p.PhotosDir)
	}
	var out []string
	for _, path := range candidates {
		if _, err := os.Stat(path); err == nil {
			out = append(out, path)
		}
	}
	return out
}

// Reset deletes the trained model and charts (and photos if includePhotos is true).
// Settings are never deleted.
func (p Paths) Reset(includePhotos bool) error {
	for _, path := range p.ToDelete(includePhotos) {
		if err := os.RemoveAll(path); err != nil {
			return err
		}
	}
	return nil
}
