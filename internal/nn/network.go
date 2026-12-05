package nn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/npz"
)

// NeuralNetwork is a multi-layer perceptron trained with SGD + momentum.
type NeuralNetwork struct {
	Layers         []int
	Activation     string
	Weights        []*mat.Dense
	Biases         [][]float64
	WeightVelocity []*mat.Dense
	BiasVelocity   [][]float64
	GradientNorms  []float64
}

// New creates a NeuralNetwork with He (ReLU) or LeCun (Sigmoid/Tanh) Gaussian weight init.
func New(layers []int, activation string, initScale float64, seed uint64) (*NeuralNetwork, error) {
	if len(layers) < 2 {
		return nil, fmt.Errorf("nn: need at least 2 layers, got %d", len(layers))
	}
	if _, err := getActivation(activation); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed, 0))
	nPairs := len(layers) - 1
	gain := 1.0
	if strings.Contains(activation, "relu") {
		gain = 2.0
	}

	net := &NeuralNetwork{
		Layers:         append([]int(nil), layers...),
		Activation:     activation,
		Weights:        make([]*mat.Dense, nPairs),
		Biases:         make([][]float64, nPairs),
		WeightVelocity: make([]*mat.Dense, nPairs),
		BiasVelocity:   make([][]float64, nPairs),
		GradientNorms:  make([]float64, nPairs),
	}

	for i := range nPairs {
		nIn, nOut := layers[i], layers[i+1]
		std := initScale * math.Sqrt(gain/float64(nIn))
		wData := make([]float64, nIn*nOut)
		for k := range wData {
			wData[k] = rng.NormFloat64() * std
		}
		net.Weights[i] = mat.NewDense(nIn, nOut, wData)
		net.Biases[i] = make([]float64, nOut)
		net.WeightVelocity[i] = mat.NewDense(nIn, nOut, nil)
		net.BiasVelocity[i] = make([]float64, nOut)
	}
	return net, nil
}

// NumParams returns the total number of learnable weights and biases.
func (n *NeuralNetwork) NumParams() int {
	total := 0
	for i, w := range n.Weights {
		r, c := w.Dims()
		total += r*c + len(n.Biases[i])
	}
	return total
}

// Forward runs X ([N, D_in]) through all layers and returns [X, A1, ..., P].
func (n *NeuralNetwork) Forward(X *mat.Dense) []*mat.Dense {
	act, _ := getActivation(n.Activation)
	activations := make([]*mat.Dense, 0, len(n.Weights)+1)
	activations = append(activations, X)

	for i, W := range n.Weights {
		prev := activations[len(activations)-1]
		r, _ := prev.Dims()
		_, c := W.Dims()
		Z := mat.NewDense(r, c, nil)
		Z.Mul(prev, W)
		addBiasInPlace(Z, n.Biases[i])

		if i == len(n.Weights)-1 {
			activations = append(activations, Softmax(Z))
		} else {
			applyFuncInPlace(Z, act.Forward)
			activations = append(activations, Z)
		}
	}
	return activations
}

// Predict returns the final output probability matrix ([N, C]).
func (n *NeuralNetwork) Predict(X *mat.Dense) *mat.Dense {
	acts := n.Forward(X)
	return acts[len(acts)-1]
}

// Loss computes mean cross-entropy loss between predicted probabilities P and one-hot Y.
func Loss(P, Y *mat.Dense) float64 {
	r, c := P.Dims()
	pRaw, pStride := P.RawMatrix().Data, P.RawMatrix().Stride
	yRaw, yStride := Y.RawMatrix().Data, Y.RawMatrix().Stride
	var total float64
	for i := range r {
		for j := range c {
			yVal := yRaw[i*yStride+j]
			if yVal != 0 {
				total += yVal * math.Log(pRaw[i*pStride+j]+1e-9)
			}
		}
	}
	return -total / float64(r)
}

// TrainStep performs one mini-batch forward + backward + SGD-momentum update and returns the batch loss.
func (n *NeuralNetwork) TrainStep(X, Y *mat.Dense, lr, momentum, l2, dropout float64, rng *rand.Rand) float64 {
	act, _ := getActivation(n.Activation)
	numLayers := len(n.Weights)
	batchSize, _ := X.Dims()

	activations := make([]*mat.Dense, 0, numLayers+1)
	derivatives := make([]*mat.Dense, 0, numLayers-1)
	activations = append(activations, X)

	// 1. Forward pass with derivatives and optional inverted dropout.
	for i, W := range n.Weights {
		prev := activations[len(activations)-1]
		r, _ := prev.Dims()
		_, c := W.Dims()
		Z := mat.NewDense(r, c, nil)
		Z.Mul(prev, W)
		addBiasInPlace(Z, n.Biases[i])

		if i == numLayers-1 {
			activations = append(activations, Softmax(Z))
			continue
		}

		A := mat.NewDense(r, c, nil)
		D := mat.NewDense(r, c, nil)
		zData := Z.RawMatrix().Data
		aData := A.RawMatrix().Data
		dData := D.RawMatrix().Data
		for idx, zv := range zData {
			av := act.Forward(zv)
			dv := act.DerivFromAct(av)
			if dropout > 0 && rng != nil {
				if rng.Float64() < dropout {
					av, dv = 0, 0
				} else {
					scale := 1.0 / (1.0 - dropout)
					av *= scale
					dv *= scale
				}
			}
			aData[idx] = av
			dData[idx] = dv
		}
		activations = append(activations, A)
		derivatives = append(derivatives, D)
	}

	loss := Loss(activations[len(activations)-1], Y)

	// 2. Backpropagation.
	errMat := mat.NewDense(batchSize, n.Layers[numLayers], nil)
	errMat.Sub(activations[len(activations)-1], Y)
	errMat.Scale(1.0/float64(batchSize), errMat)

	for i := numLayers - 1; i >= 0; i-- {
		aPrev := activations[i]
		wRows, wCols := n.Weights[i].Dims()

		gradW := mat.NewDense(wRows, wCols, nil)
		gradW.Mul(aPrev.T(), errMat)
		if l2 != 0 {
			wData := n.Weights[i].RawMatrix().Data
			gData := gradW.RawMatrix().Data
			for k := range gData {
				gData[k] += l2 * wData[k]
			}
		}

		gradB := colSum(errMat)
		n.GradientNorms[i] = mat.Norm(gradW, 2) / math.Sqrt(float64(wRows*wCols))

		if i > 0 {
			nextErr := mat.NewDense(batchSize, wRows, nil)
			nextErr.Mul(errMat, n.Weights[i].T())
			nextErr.MulElem(nextErr, derivatives[i-1])
			errMat = nextErr
		}

		// 3. SGD with momentum update.
		vW := n.WeightVelocity[i].RawMatrix().Data
		gW := gradW.RawMatrix().Data
		wData := n.Weights[i].RawMatrix().Data
		for k := range wData {
			vW[k] = momentum*vW[k] - lr*gW[k]
			wData[k] += vW[k]
		}
		vB := n.BiasVelocity[i]
		bData := n.Biases[i]
		for k := range bData {
			vB[k] = momentum*vB[k] - lr*gradB[k]
			bData[k] += vB[k]
		}
	}

	return loss
}

// Clone returns a deep copy of the network (including velocities and gradient norms).
func (n *NeuralNetwork) Clone() *NeuralNetwork {
	nPairs := len(n.Weights)
	cp := &NeuralNetwork{
		Layers:         append([]int(nil), n.Layers...),
		Activation:     n.Activation,
		Weights:        make([]*mat.Dense, nPairs),
		Biases:         make([][]float64, nPairs),
		WeightVelocity: make([]*mat.Dense, nPairs),
		BiasVelocity:   make([][]float64, nPairs),
		GradientNorms:  append([]float64(nil), n.GradientNorms...),
	}
	for i := range nPairs {
		cp.Weights[i] = mat.DenseCopyOf(n.Weights[i])
		cp.WeightVelocity[i] = mat.DenseCopyOf(n.WeightVelocity[i])
		cp.Biases[i] = append([]float64(nil), n.Biases[i]...)
		cp.BiasVelocity[i] = append([]float64(nil), n.BiasVelocity[i]...)
	}
	return cp
}

// Save writes the network to a NumPy-compatible .npz file (float32 weights/biases).
func (n *NeuralNetwork) Save(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	layersI64 := make([]int64, len(n.Layers))
	for i, l := range n.Layers {
		layersI64[i] = int64(l)
	}
	arrays := map[string]npz.Array{
		"layers":     npz.FromInt64(layersI64, len(layersI64)),
		"activation": npz.FromString(n.Activation),
	}
	for i, W := range n.Weights {
		r, c := W.Dims()
		f32 := make([]float32, r*c)
		for row := range r {
			for col := range c {
				f32[row*c+col] = float32(W.At(row, col))
			}
		}
		arrays[fmt.Sprintf("W%d", i)] = npz.FromFloat32(f32, r, c)

		b32 := make([]float32, len(n.Biases[i]))
		for j, v := range n.Biases[i] {
			b32[j] = float32(v)
		}
		arrays[fmt.Sprintf("b%d", i)] = npz.FromFloat32(b32, len(b32))
	}
	return npz.WriteNPZ(path, arrays, false)
}

// Load reads a NeuralNetwork from a .npz file created by Go or Python.
func Load(path string) (*NeuralNetwork, error) {
	arrays, err := npz.ReadNPZ(path)
	if err != nil {
		return nil, err
	}
	layersArr, ok := arrays["layers"]
	if !ok {
		return nil, fmt.Errorf("nn: missing layers in %s", path)
	}
	layers64, err := layersArr.AsInt64()
	if err != nil {
		return nil, err
	}
	layers := make([]int, len(layers64))
	for i, v := range layers64 {
		layers[i] = int(v)
	}
	actArr, ok := arrays["activation"]
	if !ok {
		return nil, fmt.Errorf("nn: missing activation in %s", path)
	}
	act, err := actArr.AsString()
	if err != nil {
		return nil, err
	}

	net, err := New(layers, act, 1.0, 0)
	if err != nil {
		return nil, err
	}
	for i := range net.Weights {
		wKey := fmt.Sprintf("W%d", i)
		bKey := fmt.Sprintf("b%d", i)
		wArr, ok := arrays[wKey]
		if !ok {
			return nil, fmt.Errorf("nn: missing %s in %s", wKey, path)
		}
		bArr, ok := arrays[bKey]
		if !ok {
			return nil, fmt.Errorf("nn: missing %s in %s", bKey, path)
		}
		wVals, err := wArr.AsFloat64()
		if err != nil {
			return nil, err
		}
		bVals, err := bArr.AsFloat64()
		if err != nil {
			return nil, err
		}
		r, c := net.Weights[i].Dims()
		if len(wVals) != r*c {
			return nil, fmt.Errorf("nn: %s size %d != %dx%d", wKey, len(wVals), r, c)
		}
		if len(bVals) != len(net.Biases[i]) {
			return nil, fmt.Errorf("nn: %s size %d != %d", bKey, len(bVals), len(net.Biases[i]))
		}
		net.Weights[i] = mat.NewDense(r, c, wVals)
		net.Biases[i] = bVals
	}
	return net, nil
}

func addBiasInPlace(Z *mat.Dense, b []float64) {
	r, c := Z.Dims()
	data := Z.RawMatrix().Data
	stride := Z.RawMatrix().Stride
	for i := range r {
		row := data[i*stride : i*stride+c]
		for j := range c {
			row[j] += b[j]
		}
	}
}

func applyFuncInPlace(Z *mat.Dense, fn func(float64) float64) {
	r, c := Z.Dims()
	data := Z.RawMatrix().Data
	stride := Z.RawMatrix().Stride
	for i := range r {
		row := data[i*stride : i*stride+c]
		for j := range c {
			row[j] = fn(row[j])
		}
	}
}

func colSum(M *mat.Dense) []float64 {
	r, c := M.Dims()
	out := make([]float64, c)
	data := M.RawMatrix().Data
	stride := M.RawMatrix().Stride
	for i := range r {
		row := data[i*stride : i*stride+c]
		for j := range c {
			out[j] += row[j]
		}
	}
	return out
}
