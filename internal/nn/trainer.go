package nn

import (
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/data"
)

// History stores per-epoch and per-batch training metrics.
type History struct {
	TrainLoss []float64
	ValLoss   []float64
	TrainAcc  []float64
	ValAcc    []float64
	LR        []float64
	BatchX    []float64
	BatchLoss []float64
	Gradients [][]float64
	Inactive  [][]float64
	Seconds   []float64
}

// TrainParams configures a single training epoch.
type TrainParams struct {
	LR       float64
	Noise    float64
	Batch    int
	Momentum float64
	L2       float64
	Dropout  float64
	Rotation float64
	Shift    int
}

// EpochMetrics summarizes the outcome of one epoch.
type EpochMetrics struct {
	TrainLoss float64
	ValLoss   float64
	TrainAcc  float64
	ValAcc    float64
}

// TrainingSnapshot is an immutable copy of training progress for UI rendering.
type TrainingSnapshot struct {
	History        History
	Weights        []*mat.Dense
	InitialWeights []*mat.Dense
}

// Trainer manages train/validation splitting, epochs, and metric history.
type Trainer struct {
	RNG            *rand.Rand
	TrainPhotos    [][]uint8
	TrainDigits    []int
	ValDigits      []int
	XTrain         *mat.Dense
	YTrain         *mat.Dense
	XVal           *mat.Dense
	YVal           *mat.Dense
	Net            *NeuralNetwork
	InitScale      float64
	InitialWeights []*mat.Dense
	History        History
}

// NewTrainer splits photos 90% train / 10% validation and initializes the network.
func NewTrainer(hidden []int, activation string, initScale float64, seed uint64, photos [][]uint8, digits []int) (*Trainer, error) {
	rng := rand.New(rand.NewPCG(seed, 0))
	n := len(digits)
	order := rng.Perm(n)
	nVal := n / 10

	valPhotos := make([][]uint8, nVal)
	valDigits := make([]int, nVal)
	for i := range nVal {
		idx := order[i]
		valPhotos[i] = photos[idx]
		valDigits[i] = digits[idx]
	}

	trainPhotos := make([][]uint8, n-nVal)
	trainDigits := make([]int, n-nVal)
	for i := nVal; i < n; i++ {
		idx := order[i]
		trainPhotos[i-nVal] = photos[idx]
		trainDigits[i-nVal] = digits[idx]
	}

	layers := make([]int, 0, len(hidden)+2)
	layers = append(layers, data.ImageSize)
	layers = append(layers, hidden...)
	layers = append(layers, 10)

	net, err := New(layers, activation, initScale, seed)
	if err != nil {
		return nil, err
	}
	initWeights := make([]*mat.Dense, len(net.Weights))
	for i, w := range net.Weights {
		initWeights[i] = mat.DenseCopyOf(w)
	}

	return &Trainer{
		RNG:            rng,
		TrainPhotos:    trainPhotos,
		TrainDigits:    trainDigits,
		ValDigits:      valDigits,
		XTrain:         data.Normalize(trainPhotos),
		YTrain:         data.OneHot(trainDigits),
		XVal:           data.Normalize(valPhotos),
		YVal:           data.OneHot(valDigits),
		Net:            net,
		InitScale:      initScale,
		InitialWeights: initWeights,
	}, nil
}

// Epoch returns the number of completed epochs.
func (t *Trainer) Epoch() int {
	return len(t.History.ValAcc)
}

// Exploded reports whether weights/loss became NaN or Inf.
func (t *Trainer) Exploded() bool {
	if len(t.History.TrainLoss) == 0 {
		return false
	}
	last := t.History.TrainLoss[len(t.History.TrainLoss)-1]
	return math.IsNaN(last) || math.IsInf(last, 0)
}

// RunEpoch executes one full pass over the training set and records metrics.
func (t *Trainer) RunEpoch(p TrainParams) EpochMetrics {
	start := time.Now()
	if p.Batch <= 0 {
		p.Batch = 32
	}
	curEpoch := t.Epoch()

	augPhotos := data.Augment(t.TrainPhotos, t.RNG, p.Rotation, p.Shift)
	X := data.AddNoise(data.Normalize(augPhotos), p.Noise, t.RNG)

	nTrain := len(t.TrainDigits)
	order := t.RNG.Perm(nTrain)
	nBatches := (nTrain + p.Batch - 1) / p.Batch
	gradAcc := make([]float64, len(t.Net.Weights))

	for k := range nBatches {
		lo := k * p.Batch
		hi := min(lo+p.Batch, nTrain)
		group := order[lo:hi]
		xBatch := gatherRows(X, group)
		yBatch := gatherRows(t.YTrain, group)

		loss := t.Net.TrainStep(xBatch, yBatch, p.LR, p.Momentum, p.L2, p.Dropout, t.RNG)
		t.History.BatchLoss = append(t.History.BatchLoss, loss)
		t.History.BatchX = append(t.History.BatchX, float64(curEpoch)+float64(k+1)/float64(nBatches))
		for i, g := range t.Net.GradientNorms {
			gradAcc[i] += g
		}
	}

	for i := range gradAcc {
		gradAcc[i] /= float64(nBatches)
	}

	valOutputs := t.Net.Forward(t.XVal)
	pTrain := t.Net.Predict(t.XTrain)
	pVal := valOutputs[len(valOutputs)-1]

	trainLoss := Loss(pTrain, t.YTrain)
	valLoss := Loss(pVal, t.YVal)
	trainAcc := Accuracy(pTrain, t.TrainDigits)
	valAcc := Accuracy(pVal, t.ValDigits)

	inactive := make([]float64, 0, max(0, len(valOutputs)-2))
	for i := 1; i < len(valOutputs)-1; i++ {
		inactive = append(inactive, fractionInactive(valOutputs[i], 1e-3))
	}

	t.History.TrainLoss = append(t.History.TrainLoss, trainLoss)
	t.History.ValLoss = append(t.History.ValLoss, valLoss)
	t.History.TrainAcc = append(t.History.TrainAcc, trainAcc)
	t.History.ValAcc = append(t.History.ValAcc, valAcc)
	t.History.LR = append(t.History.LR, p.LR)
	t.History.Gradients = append(t.History.Gradients, gradAcc)
	t.History.Inactive = append(t.History.Inactive, inactive)
	t.History.Seconds = append(t.History.Seconds, time.Since(start).Seconds())

	return EpochMetrics{
		TrainLoss: trainLoss,
		ValLoss:   valLoss,
		TrainAcc:  trainAcc,
		ValAcc:    valAcc,
	}
}

// Snapshot returns a deep copy of history and weights safe for concurrent reading.
func (t *Trainer) Snapshot() TrainingSnapshot {
	h := History{
		TrainLoss: append([]float64(nil), t.History.TrainLoss...),
		ValLoss:   append([]float64(nil), t.History.ValLoss...),
		TrainAcc:  append([]float64(nil), t.History.TrainAcc...),
		ValAcc:    append([]float64(nil), t.History.ValAcc...),
		LR:        append([]float64(nil), t.History.LR...),
		BatchX:    append([]float64(nil), t.History.BatchX...),
		BatchLoss: append([]float64(nil), t.History.BatchLoss...),
		Seconds:   append([]float64(nil), t.History.Seconds...),
		Gradients: make([][]float64, len(t.History.Gradients)),
		Inactive:  make([][]float64, len(t.History.Inactive)),
	}
	for i, g := range t.History.Gradients {
		h.Gradients[i] = append([]float64(nil), g...)
	}
	for i, in := range t.History.Inactive {
		h.Inactive[i] = append([]float64(nil), in...)
	}
	weights := make([]*mat.Dense, len(t.Net.Weights))
	for i, w := range t.Net.Weights {
		weights[i] = mat.DenseCopyOf(w)
	}
	return TrainingSnapshot{
		History:        h,
		Weights:        weights,
		InitialWeights: t.InitialWeights,
	}
}

// Accuracy computes the fraction of rows where argmax(P) == digits[i].
func Accuracy(P *mat.Dense, digits []int) float64 {
	r, c := P.Dims()
	if r == 0 {
		return 0
	}
	correct := 0
	data := P.RawMatrix().Data
	stride := P.RawMatrix().Stride
	for i := range r {
		row := data[i*stride : i*stride+c]
		bestIdx := 0
		bestVal := row[0]
		for j := 1; j < c; j++ {
			if row[j] > bestVal {
				bestVal = row[j]
				bestIdx = j
			}
		}
		if bestIdx == digits[i] {
			correct++
		}
	}
	return float64(correct) / float64(r)
}

// TestOn runs net on altered/noised photos and returns (X, probabilities).
func TestOn(net *NeuralNetwork, photos [][]uint8, noise, rotation float64, thickness int) (*mat.Dense, *mat.Dense) {
	rng := rand.New(rand.NewPCG(0, 0))
	altered := data.Alter(photos, rotation, thickness)
	X := data.AddNoise(data.Normalize(altered), noise, rng)
	return X, net.Predict(X)
}

// RobustnessCurve holds (x values, accuracies) for noise or rotation sweeps.
type RobustnessCurve struct {
	Values     []float64
	Accuracies []float64
}

// Robustness evaluates accuracy across 13 noise levels [0..0.6] and 13 angles [-45..45].
func Robustness(net *NeuralNetwork, photos [][]uint8, digits []int) (noiseCurve, rotCurve RobustnessCurve) {
	noiseCurve.Values = linspace(0, 0.6, 13)
	noiseCurve.Accuracies = make([]float64, len(noiseCurve.Values))
	for i, s := range noiseCurve.Values {
		_, p := TestOn(net, photos, s, 0, 0)
		noiseCurve.Accuracies[i] = Accuracy(p, digits)
	}

	rotCurve.Values = linspace(-45, 45, 13)
	rotCurve.Accuracies = make([]float64, len(rotCurve.Values))
	for i, deg := range rotCurve.Values {
		_, p := TestOn(net, photos, 0, deg, 0)
		rotCurve.Accuracies[i] = Accuracy(p, digits)
	}
	return noiseCurve, rotCurve
}

// PCA2D projects rows of X ([N, D]) onto the top 2 principal components using SVD.
func PCA2D(X *mat.Dense) [][2]float64 {
	r, c := X.Dims()
	out := make([][2]float64, r)
	if r < 2 || c < 2 {
		return out
	}

	centered := mat.DenseCopyOf(X)
	raw := centered.RawMatrix().Data
	stride := centered.RawMatrix().Stride
	for j := range c {
		var sum float64
		for i := range r {
			sum += raw[i*stride+j]
		}
		mean := sum / float64(r)
		for i := range r {
			raw[i*stride+j] -= mean
		}
	}

	var svd mat.SVD
	if !svd.Factorize(centered, mat.SVDThin) {
		return out
	}
	var u mat.Dense
	svd.UTo(&u)
	vals := svd.Values(nil)
	s0, s1 := 0.0, 0.0
	if len(vals) > 0 {
		s0 = vals[0]
	}
	if len(vals) > 1 {
		s1 = vals[1]
	}
	for i := range r {
		out[i] = [2]float64{u.At(i, 0) * s0, u.At(i, 1) * s1}
	}
	return out
}

func gatherRows(M *mat.Dense, indices []int) *mat.Dense {
	_, c := M.Dims()
	out := mat.NewDense(len(indices), c, nil)
	src := M.RawMatrix().Data
	srcStride := M.RawMatrix().Stride
	dst := out.RawMatrix().Data
	dstStride := out.RawMatrix().Stride
	for i, idx := range indices {
		copy(dst[i*dstStride:i*dstStride+c], src[idx*srcStride:idx*srcStride+c])
	}
	return out
}

func fractionInactive(A *mat.Dense, tol float64) float64 {
	r, c := A.Dims()
	if r == 0 || c == 0 {
		return 0
	}
	data := A.RawMatrix().Data
	stride := A.RawMatrix().Stride
	inactive := 0
	for j := range c {
		var sum, sumSq float64
		for i := range r {
			v := data[i*stride+j]
			sum += v
			sumSq += v * v
		}
		mean := sum / float64(r)
		variance := max(0, sumSq/float64(r)-mean*mean)
		if math.Sqrt(variance) < tol {
			inactive++
		}
	}
	return float64(inactive) / float64(c)
}

func linspace(lo, hi float64, n int) []float64 {
	out := make([]float64, n)
	if n == 1 {
		out[0] = lo
		return out
	}
	step := (hi - lo) / float64(n-1)
	for i := range n {
		out[i] = lo + float64(i)*step
	}
	return out
}
