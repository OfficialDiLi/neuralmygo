package nn

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"
)

// ActivationPair defines a hidden-layer activation and its derivative expressed
// in terms of the already-computed activation output `a`.
type ActivationPair struct {
	Forward      func(z float64) float64
	DerivFromAct func(a float64) float64
}

var Activations = map[string]ActivationPair{
	"relu": {
		Forward: func(z float64) float64 {
			if z > 0 {
				return z
			}
			return 0
		},
		DerivFromAct: func(a float64) float64 {
			if a > 0 {
				return 1
			}
			return 0
		},
	},
	"leaky relu": {
		Forward: func(z float64) float64 {
			if z > 0 {
				return z
			}
			return 0.01 * z
		},
		DerivFromAct: func(a float64) float64 {
			if a > 0 {
				return 1
			}
			return 0.01
		},
	},
	"sigmoid": {
		Forward: func(z float64) float64 {
			return 1.0 / (1.0 + math.Exp(-z))
		},
		DerivFromAct: func(a float64) float64 {
			return a * (1.0 - a)
		},
	},
	"tanh": {
		Forward: math.Tanh,
		DerivFromAct: func(a float64) float64 {
			return 1.0 - a*a
		},
	},
}

func getActivation(name string) (ActivationPair, error) {
	act, ok := Activations[name]
	if !ok {
		return ActivationPair{}, fmt.Errorf("nn: unknown activation %q", name)
	}
	return act, nil
}

// Softmax applies row-wise numerically stable softmax to Z ([N, C]).
func Softmax(Z *mat.Dense) *mat.Dense {
	r, c := Z.Dims()
	out := mat.NewDense(r, c, nil)
	src := Z.RawMatrix().Data
	srcStride := Z.RawMatrix().Stride
	dst := out.RawMatrix().Data
	dstStride := out.RawMatrix().Stride

	for i := range r {
		rowIn := src[i*srcStride : i*srcStride+c]
		rowOut := dst[i*dstStride : i*dstStride+c]
		maxVal := rowIn[0]
		for j := 1; j < c; j++ {
			if rowIn[j] > maxVal {
				maxVal = rowIn[j]
			}
		}
		var sum float64
		for j := range c {
			e := math.Exp(rowIn[j] - maxVal)
			rowOut[j] = e
			sum += e
		}
		inv := 1.0 / sum
		for j := range c {
			rowOut[j] *= inv
		}
	}
	return out
}

// SoftmaxSteps computes the 3 educational steps of softmax for a single 1D logit vector:
// shifted = (z - max(z)) / temperature, expVals = exp(shifted), probs = expVals / sum(expVals).
func SoftmaxSteps(z []float64, temperature float64) (shifted, expVals, probs []float64) {
	n := len(z)
	shifted = make([]float64, n)
	expVals = make([]float64, n)
	probs = make([]float64, n)
	if n == 0 {
		return
	}
	if temperature <= 0 {
		temperature = 1.0
	}
	maxVal := z[0]
	for i := 1; i < n; i++ {
		if z[i] > maxVal {
			maxVal = z[i]
		}
	}
	var sum float64
	for i := range n {
		shifted[i] = (z[i] - maxVal) / temperature
		expVals[i] = math.Exp(shifted[i])
		sum += expVals[i]
	}
	inv := 1.0 / sum
	for i := range n {
		probs[i] = expVals[i] * inv
	}
	return shifted, expVals, probs
}
