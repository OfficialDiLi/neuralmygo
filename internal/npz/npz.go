package npz

import (
	"archive/zip"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ReadNPZ reads all .npy entries from a NumPy .npz archive.
func ReadNPZ(path string) (map[string]Array, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return nil, fmt.Errorf("npz: open %s: %w", path, err)
	}
	defer zr.Close()

	out := make(map[string]Array, len(zr.File))
	for _, f := range zr.File {
		if !strings.HasSuffix(f.Name, ".npy") {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return nil, fmt.Errorf("npz: open entry %s: %w", f.Name, err)
		}
		arr, readErr := ReadNPY(rc)
		closeErr := rc.Close()
		if readErr != nil {
			return nil, fmt.Errorf("npz: read entry %s: %w", f.Name, readErr)
		}
		if closeErr != nil {
			return nil, fmt.Errorf("npz: close entry %s: %w", f.Name, closeErr)
		}
		key := strings.TrimSuffix(f.Name, ".npy")
		out[key] = arr
	}
	return out, nil
}

// WriteNPZ writes a map of named Arrays to a .npz archive atomically via a temp file.
func WriteNPZ(path string, arrays map[string]Array, compress bool) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("npz: mkdir: %w", err)
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return fmt.Errorf("npz: create %s: %w", tmp, err)
	}

	zw := zip.NewWriter(f)
	keys := make([]string, 0, len(arrays))
	for k := range arrays {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	method := zip.Store
	if compress {
		method = zip.Deflate
	}

	for _, k := range keys {
		hdr := &zip.FileHeader{
			Name:   k + ".npy",
			Method: method,
		}
		w, err := zw.CreateHeader(hdr)
		if err != nil {
			_ = zw.Close()
			_ = f.Close()
			_ = os.Remove(tmp)
			return fmt.Errorf("npz: create zip entry %s: %w", k, err)
		}
		if err := WriteNPY(w, arrays[k]); err != nil {
			_ = zw.Close()
			_ = f.Close()
			_ = os.Remove(tmp)
			return fmt.Errorf("npz: write zip entry %s: %w", k, err)
		}
	}

	if err := zw.Close(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return fmt.Errorf("npz: close zip: %w", err)
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("npz: close file: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("npz: rename %s: %w", path, err)
	}
	return nil
}
