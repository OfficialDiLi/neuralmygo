package data

import (
	"math"
	"testing"

	"neuralmygo/internal/storage"
)

func TestNormalizeAndOneHot(t *testing.T) {
	p0 := make([]uint8, ImageSize)
	p1 := make([]uint8, ImageSize)
	p1[0] = 255
	p1[100] = 128

	X := Normalize([][]uint8{p0, p1})
	r, c := X.Dims()
	if r != 2 || c != ImageSize {
		t.Fatalf("unexpected X dims: %dx%d", r, c)
	}
	if X.At(0, 0) != 0 || X.At(1, 0) != 1.0 {
		t.Fatalf("unexpected normalized values: %v, %v", X.At(0, 0), X.At(1, 0))
	}

	Y := OneHot([]int{3, 9})
	yr, yc := Y.Dims()
	if yr != 2 || yc != 10 {
		t.Fatalf("unexpected Y dims: %dx%d", yr, yc)
	}
	if Y.At(0, 3) != 1 || Y.At(1, 9) != 1 || Y.At(0, 0) != 0 {
		t.Fatalf("unexpected one-hot values")
	}
}

func TestRotateShiftAndAlter(t *testing.T) {
	img := make([]uint8, ImageSize)
	for y := 10; y < 18; y++ {
		for x := 12; x < 16; x++ {
			img[y*ImageSide+x] = 200
		}
	}

	same := RotateShift28(img, 0, 0, 0)
	for i := range img {
		if same[i] != img[i] {
			t.Fatalf("identity rotate/shift differed at %d: %d != %d", i, same[i], img[i])
		}
	}

	thick := Alter([][]uint8{img}, 0, 1)[0]
	thin := Alter([][]uint8{img}, 0, -1)[0]
	if nonZero(thick) <= nonZero(img) {
		t.Fatalf("expected dilation to increase non-zero pixels (%d <= %d)", nonZero(thick), nonZero(img))
	}
	if nonZero(thin) >= nonZero(img) {
		t.Fatalf("expected erosion to decrease non-zero pixels (%d >= %d)", nonZero(thin), nonZero(img))
	}
}

func TestPrepareDrawingCenterOfMass(t *testing.T) {
	// Empty drawing returns ok=false.
	if _, ok := PrepareDrawing(make([]uint8, 280*280), 280, 280); ok {
		t.Fatalf("expected empty drawing to return ok=false")
	}

	// Off-center rectangle in top-left corner of 280x280 canvas.
	buf := make([]uint8, 280*280)
	for y := 10; y < 70; y++ {
		for x := 10; x < 40; x++ {
			buf[y*280+x] = 255
		}
	}
	out, ok := PrepareDrawing(buf, 280, 280)
	if !ok || len(out) != ImageSize {
		t.Fatalf("expected PrepareDrawing to succeed, got ok=%v len=%d", ok, len(out))
	}

	var sum, sumX, sumY float64
	for y := range ImageSide {
		for x := range ImageSide {
			v := float64(out[y*ImageSide+x])
			sum += v
			sumX += float64(x) * v
			sumY += float64(y) * v
		}
	}
	cx, cy := sumX/sum, sumY/sum
	if math.Abs(cx-13.5) > 1.0 || math.Abs(cy-13.5) > 1.0 {
		t.Fatalf("expected center of mass near (13.5, 13.5), got (%.2f, %.2f)", cx, cy)
	}
}

func TestSaveAndLoadPhotosRoundTrip(t *testing.T) {
	paths := storage.NewPaths(t.TempDir())
	var ds MNISTDataset
	for d := range 10 {
		for k := range 3 {
			img := make([]uint8, ImageSize)
			img[d*ImageSide+k] = uint8(100 + d*10 + k)
			ds.XTrain = append(ds.XTrain, img)
			ds.YTrain = append(ds.YTrain, d)
		}
		img := make([]uint8, ImageSize)
		img[d] = uint8(200 + d)
		ds.XTest = append(ds.XTest, img)
		ds.YTest = append(ds.YTest, d)
	}

	nTrain, nTest, err := SaveCollection(paths, ds, 2, 1, nil)
	if err != nil {
		t.Fatalf("SaveCollection: %v", err)
	}
	if nTrain != 20 || nTest != 10 {
		t.Fatalf("unexpected counts: train=%d test=%d", nTrain, nTest)
	}
	if got := CountPhotos(paths, "train"); got != 20 {
		t.Fatalf("CountPhotos(train)=%d, want 20", got)
	}

	photos, digits, err := LoadPhotos(paths, "train")
	if err != nil {
		t.Fatalf("LoadPhotos(train): %v", err)
	}
	if len(photos) != 20 || len(digits) != 20 {
		t.Fatalf("loaded mismatch: %d photos, %d digits", len(photos), len(digits))
	}
}

func nonZero(img []uint8) int {
	n := 0
	for _, v := range img {
		if v > 0 {
			n++
		}
	}
	return n
}
