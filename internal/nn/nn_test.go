package nn

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/data"
)

func TestNumericalGradientCheck(t *testing.T) {
	for _, act := range []string{"tanh", "sigmoid"} {
		net, err := New([]int{4, 3, 2}, act, 1.0, 7)
		if err != nil {
			t.Fatal(err)
		}
		X := mat.NewDense(2, 4, []float64{
			0.2, -0.5, 0.8, 0.1,
			-0.3, 0.7, -0.2, 0.9,
		})
		Y := mat.NewDense(2, 2, []float64{
			1, 0,
			0, 1,
		})

		// Compute analytical update on a clone with lr=1.0, momentum=0, l2=0.
		clone := net.Clone()
		clone.TrainStep(X, Y, 1.0, 0.0, 0.0, 0.0, nil)

		const eps = 1e-5
		for l := range net.Weights {
			r, c := net.Weights[l].Dims()
			for i := range r {
				for j := range c {
					orig := net.Weights[l].At(i, j)

					net.Weights[l].Set(i, j, orig+eps)
					lossPlus := Loss(net.Predict(X), Y)

					net.Weights[l].Set(i, j, orig-eps)
					lossMinus := Loss(net.Predict(X), Y)

					net.Weights[l].Set(i, j, orig)

					numGrad := (lossPlus - lossMinus) / (2 * eps)
					analGrad := orig - clone.Weights[l].At(i, j) // since W_new = W - 1.0 * grad
					if math.Abs(numGrad-analGrad) > 1e-5 {
						t.Fatalf("%s W[%d](%d,%d): num=%.6f anal=%.6f", act, l, i, j, numGrad, analGrad)
					}
				}
			}
		}
	}
}

func TestOverfitSynthetic(t *testing.T) {
	// 40 synthetic 28x28 images: digit 0 has top-left block, digit 1 has bottom-right block.
	photos := make([][]uint8, 40)
	digits := make([]int, 40)
	for i := range 40 {
		img := make([]uint8, data.ImageSize)
		d := i % 2
		digits[i] = d
		startRow := 4 + d*12
		for y := startRow; y < startRow+8; y++ {
			for x := startRow; x < startRow+8; x++ {
				img[y*data.ImageSide+x] = 255
			}
		}
		photos[i] = img
	}

	trainer, err := NewTrainer([]int{16}, "relu", 1.0, 1, photos, digits)
	if err != nil {
		t.Fatal(err)
	}
	params := TrainParams{
		LR:       0.1,
		Batch:    8,
		Momentum: 0.9,
		L2:       1e-4,
	}
	var last EpochMetrics
	for range 12 {
		last = trainer.RunEpoch(params)
	}
	if trainer.Exploded() {
		t.Fatalf("trainer exploded")
	}
	if last.TrainAcc < 0.95 || last.ValAcc < 0.95 {
		t.Fatalf("expected >=0.95 accuracy on synthetic data, got train=%.2f val=%.2f", last.TrainAcc, last.ValAcc)
	}
}

func TestModelNPZSaveLoad(t *testing.T) {
	net, err := New([]int{8, 5, 3}, "leaky relu", 1.0, 42)
	if err != nil {
		t.Fatal(err)
	}
	X := mat.NewDense(2, 8, []float64{
		0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
		0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1,
	})
	Y := mat.NewDense(2, 3, []float64{1, 0, 0, 0, 1, 0})
	net.TrainStep(X, Y, 0.05, 0.9, 1e-4, 0, rand.New(rand.NewPCG(1, 0)))

	path := filepath.Join(t.TempDir(), "model.npz")
	if err := net.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Activation != net.Activation || loaded.NumParams() != net.NumParams() {
		t.Fatalf("metadata mismatch after load")
	}

	p1 := net.Predict(X)
	p2 := loaded.Predict(X)
	r, c := p1.Dims()
	for i := range r {
		for j := range c {
			if math.Abs(p1.At(i, j)-p2.At(i, j)) > 1e-5 {
				t.Fatalf("prediction mismatch at (%d,%d): %v vs %v", i, j, p1.At(i, j), p2.At(i, j))
			}
		}
	}
}

func TestSoftmaxStepsAndPCA2D(t *testing.T) {
	_, _, probsSharp := SoftmaxSteps([]float64{1, 2, 5}, 0.5)
	_, _, probsFlat := SoftmaxSteps([]float64{1, 2, 5}, 2.0)
	var sum float64
	for _, p := range probsSharp {
		sum += p
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("softmax sum=%v", sum)
	}
	if probsSharp[2] <= probsFlat[2] {
		t.Fatalf("expected lower temperature to sharpen max prob: %.4f vs %.4f", probsSharp[2], probsFlat[2])
	}

	X := mat.NewDense(5, 4, []float64{
		1, 0, 0, 0,
		0, 1, 0, 0,
		1, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	})
	pts := PCA2D(X)
	if len(pts) != 5 {
		t.Fatalf("expected 5 PCA points, got %d", len(pts))
	}
}
