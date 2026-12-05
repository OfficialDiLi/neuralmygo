package npz

import (
	"math"
	"path/filepath"
	"testing"
)

func TestNPZRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.npz")

	in := map[string]Array{
		"layers":     FromInt64([]int64{784, 64, 32, 10}, 4),
		"activation": FromString("leaky relu"),
		"W0":         FromFloat32([]float32{0.5, -1.25, 3.0, 0.0}, 2, 2),
		"W1":         FromFloat64([]float64{1.5, -2.5}, 2, 1),
		"pixels":     FromUint8([]uint8{0, 128, 255}, 1, 3),
	}

	if err := WriteNPZ(path, in, true); err != nil {
		t.Fatalf("WriteNPZ: %v", err)
	}

	out, err := ReadNPZ(path)
	if err != nil {
		t.Fatalf("ReadNPZ: %v", err)
	}

	if len(out) != len(in) {
		t.Fatalf("expected %d entries, got %d", len(in), len(out))
	}

	layers, err := out["layers"].AsInt64()
	if err != nil || len(layers) != 4 || layers[0] != 784 || layers[3] != 10 {
		t.Fatalf("layers mismatch: %v, err=%v", layers, err)
	}

	act, err := out["activation"].AsString()
	if err != nil || act != "leaky relu" {
		t.Fatalf("activation mismatch: %q, err=%v", act, err)
	}

	w0, err := out["W0"].AsFloat64()
	if err != nil || len(w0) != 4 || math.Abs(w0[1]-(-1.25)) > 1e-6 {
		t.Fatalf("W0 mismatch: %v, err=%v", w0, err)
	}
	if len(out["W0"].Shape) != 2 || out["W0"].Shape[0] != 2 || out["W0"].Shape[1] != 2 {
		t.Fatalf("W0 shape mismatch: %v", out["W0"].Shape)
	}

	w1, err := out["W1"].AsFloat64()
	if err != nil || len(w1) != 2 || w1[0] != 1.5 || w1[1] != -2.5 {
		t.Fatalf("W1 mismatch: %v, err=%v", w1, err)
	}

	px, err := out["pixels"].AsUint8()
	if err != nil || len(px) != 3 || px[0] != 0 || px[1] != 128 || px[2] != 255 {
		t.Fatalf("pixels mismatch: %v, err=%v", px, err)
	}
}
