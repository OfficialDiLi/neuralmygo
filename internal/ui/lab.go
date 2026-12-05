package ui

import (
	"math"
	"math/rand/v2"
	"sort"
	"sync"

	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/data"
	"neuralmygo/internal/nn"
)

// NeuronChange represents a manual Lab override for a single neuron.
type NeuronChange struct {
	BiasOffset float64
	Scale      float64
	Off        bool
}

// LabState holds the cloned network, manual overrides, and test-set comparison metrics.
type LabState struct {
	Original *nn.NeuralNetwork
	Modified *nn.NeuralNetwork
	Changes  map[NeuronKey]NeuronChange

	Temperature float64
	WeightNoise float64
	Pruning     float64

	fixedNoise []*mat.Dense

	mu       sync.RWMutex
	gen      int64
	OrigAcc  float64
	OrigLoss float64
	OrigConf float64
	ModAcc   float64
	ModLoss  float64
	ModConf  float64
	HasEval  bool
	Status   string
}

func newLabState() LabState {
	return LabState{
		Changes:     make(map[NeuronKey]NeuronChange),
		Temperature: 1.0,
	}
}

func (l *LabState) setOriginal(net *nn.NeuralNetwork) {
	l.Original = net
	l.Changes = make(map[NeuronKey]NeuronChange)
	l.Temperature = 1.0
	l.WeightNoise = 0
	l.Pruning = 0
	l.fixedNoise = nil
	if net != nil {
		rng := rand.New(rand.NewPCG(7, 0))
		l.fixedNoise = make([]*mat.Dense, len(net.Weights))
		for i, w := range net.Weights {
			r, c := w.Dims()
			raw := make([]float64, r*c)
			for k := range raw {
				raw[k] = rng.NormFloat64()
			}
			l.fixedNoise[i] = mat.NewDense(r, c, raw)
		}
	}
	l.applyChanges()
}

func (l *LabState) switchedOffMap() map[NeuronKey]bool {
	out := make(map[NeuronKey]bool)
	for k, ch := range l.Changes {
		if ch.Off {
			out[k] = true
		}
	}
	return out
}

func (l *LabState) applyChanges() {
	if l.Original == nil {
		l.Modified = nil
		return
	}
	m := l.Original.Clone()

	// 1. Weight noise (% of layer weight std) + pruning (smallest |w| fraction).
	for i, w := range m.Weights {
		r, c := w.Dims()
		wData := w.RawMatrix().Data
		if l.WeightNoise > 0 && i < len(l.fixedNoise) {
			_, std := matrixStats(w)
			nData := l.fixedNoise[i].RawMatrix().Data
			for k := range wData {
				wData[k] += l.WeightNoise * std * nData[k]
			}
		}
		if l.Pruning > 0 && len(wData) > 0 {
			mags := make([]float64, len(wData))
			for k, v := range wData {
				mags[k] = math.Abs(v)
			}
			sort.Float64s(mags)
			cutoffIdx := min(len(mags)-1, int(math.Floor(l.Pruning*float64(len(mags)))))
			thresh := mags[cutoffIdx]
			for k, v := range wData {
				if math.Abs(v) <= thresh {
					wData[k] = 0
				}
			}
		}
		_ = r
		_ = c
	}

	// 2. Per-neuron bias, scale, and switch-off overrides.
	for key, ch := range l.Changes {
		if key.Layer < 0 || key.Layer >= len(m.Weights) {
			continue
		}
		w := m.Weights[key.Layer]
		r, c := w.Dims()
		if key.Index < 0 || key.Index >= c {
			continue
		}
		if ch.Off {
			for row := range r {
				w.Set(row, key.Index, 0)
			}
			m.Biases[key.Layer][key.Index] = -1e6
			continue
		}
		if ch.Scale != 0 && ch.Scale != 1.0 {
			for row := range r {
				w.Set(row, key.Index, w.At(row, key.Index)*ch.Scale)
			}
		}
		m.Biases[key.Layer][key.Index] += ch.BiasOffset
	}
	l.Modified = m
}

func (l *LabState) evaluateAsync(testPhotos [][]uint8, testDigits []int, notify func()) {
	if l.Original == nil || l.Modified == nil || len(testPhotos) == 0 {
		return
	}
	orig := l.Original.Clone()
	mod := l.Modified.Clone()
	temp := l.Temperature

	l.mu.Lock()
	l.gen++
	myGen := l.gen
	l.mu.Unlock()

	go func() {
		X := data.Normalize(testPhotos)
		Y := data.OneHot(testDigits)

		oAcc, oLoss, oConf := evalWithTemp(orig, X, Y, testDigits, 1.0)
		mAcc, mLoss, mConf := evalWithTemp(mod, X, Y, testDigits, temp)

		l.mu.Lock()
		if myGen == l.gen {
			l.OrigAcc, l.OrigLoss, l.OrigConf = oAcc, oLoss, oConf
			l.ModAcc, l.ModLoss, l.ModConf = mAcc, mLoss, mConf
			l.HasEval = true
		}
		l.mu.Unlock()
		if notify != nil {
			notify()
		}
	}()
}

func evalWithTemp(net *nn.NeuralNetwork, X, Y *mat.Dense, digits []int, temp float64) (acc, loss, meanConf float64) {
	acts := net.Forward(X)
	P := acts[len(acts)-1]
	if temp > 0 && math.Abs(temp-1.0) > 1e-6 && len(acts) >= 2 {
		lastIdx := len(net.Weights) - 1
		prev := acts[lastIdx]
		r, _ := prev.Dims()
		_, c := net.Weights[lastIdx].Dims()
		Z := mat.NewDense(r, c, nil)
		Z.Mul(prev, net.Weights[lastIdx])
		pData := make([]float64, r*c)
		for i := range r {
			logits := make([]float64, c)
			for j := range c {
				logits[j] = Z.At(i, j) + net.Biases[lastIdx][j]
			}
			_, _, probs := nn.SoftmaxSteps(logits, temp)
			copy(pData[i*c:(i+1)*c], probs)
		}
		P = mat.NewDense(r, c, pData)
	}

	acc = nn.Accuracy(P, digits)
	loss = nn.Loss(P, Y)
	r, c := P.Dims()
	var sum float64
	for i := range r {
		mx := P.At(i, 0)
		for j := 1; j < c; j++ {
			if v := P.At(i, j); v > mx {
				mx = v
			}
		}
		sum += mx
	}
	if r > 0 {
		meanConf = sum / float64(r)
	}
	return acc, loss, meanConf
}
