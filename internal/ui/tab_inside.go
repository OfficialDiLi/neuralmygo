package ui

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"

	"github.com/egoist/mygo/ui"
	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/data"
	"neuralmygo/internal/nn"
)

// InsideState holds state for Tab 5 (Inside the Network).
type InsideState struct {
	PhotoIndex  float64
	LayerIndex  int
	Temperature float64

	NeedsRefresh bool
	ModelErr     string

	Net          *nn.NeuralNetwork
	PhotoBmp     *ui.Bitmap
	WeightBmp    *ui.Bitmap
	CachedLayer  int
	CachedPhoto  int
	Activations  []*mat.Dense
	Logits       []float64
	Shifted      []float64
	ExpVals      []float64
	Probs        []float64
	HoveredCol   int
}

func newInsideState() InsideState {
	return InsideState{
		Temperature:  1.0,
		NeedsRefresh: true,
		CachedLayer:  -1,
		CachedPhoto:  -1,
		HoveredCol:   -1,
	}
}

func (a *App) ensureInside() {
	in := &a.Inside
	if !in.NeedsRefresh {
		return
	}
	in.NeedsRefresh = false
	if !a.PhotosLoaded {
		in.ModelErr = "Download photos in Tab 1 · Data first."
		return
	}
	if _, err := os.Stat(a.Paths.ModelFile); os.IsNotExist(err) {
		in.Net = nil
		in.ModelErr = "No trained model found. Train a network in Tab 2 first."
		return
	}
	net, err := nn.Load(a.Paths.ModelFile)
	if err != nil {
		in.ModelErr = err.Error()
		return
	}
	in.ModelErr = ""
	in.Net = net
	in.CachedLayer = -1
	in.CachedPhoto = -1
	in.recompute(a.TestPhotos)
}

func (in *InsideState) recompute(testPhotos [][]uint8) {
	if in.Net == nil || len(testPhotos) == 0 {
		return
	}
	idx := int(math.Round(in.PhotoIndex))
	if idx < 0 {
		idx = 0
	}
	if idx >= len(testPhotos) {
		idx = len(testPhotos) - 1
	}
	if in.LayerIndex < 0 || in.LayerIndex >= len(in.Net.Weights) {
		in.LayerIndex = 0
	}

	if idx != in.CachedPhoto {
		in.CachedPhoto = idx
		in.PhotoBmp = grayscaleBitmap(testPhotos[idx], data.ImageSide, data.ImageSide)
		X := data.Normalize([][]uint8{testPhotos[idx]})
		in.Activations = in.Net.Forward(X)
	}

	if in.LayerIndex != in.CachedLayer {
		in.CachedLayer = in.LayerIndex
		in.WeightBmp = weightMatrixBitmap(in.Net.Weights[in.LayerIndex])
	}

	// Compute raw pre-activation z for the selected layer.
	prev := in.Activations[in.LayerIndex]
	W := in.Net.Weights[in.LayerIndex]
	_, cols := W.Dims()
	Z := mat.NewDense(1, cols, nil)
	Z.Mul(prev, W)
	in.Logits = make([]float64, cols)
	for j := range cols {
		in.Logits[j] = Z.At(0, j) + in.Net.Biases[in.LayerIndex][j]
	}
	if in.LayerIndex == len(in.Net.Weights)-1 {
		in.Shifted, in.ExpVals, in.Probs = nn.SoftmaxSteps(in.Logits, in.Temperature)
	} else {
		in.Shifted, in.ExpVals, in.Probs = nil, nil, nil
	}
}

func weightMatrixBitmap(W *mat.Dense) *ui.Bitmap {
	r, c := W.Dims()
	maxAbs := 1e-6
	for i := range r {
		for j := range c {
			if av := math.Abs(W.At(i, j)); av > maxAbs {
				maxAbs = av
			}
		}
	}
	img := image.NewRGBA(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.SetRGBA(j, i, divergingColor(W.At(i, j)/maxAbs))
		}
	}
	return ui.NewBitmap(img).Pixelated()
}

func (a *App) viewInsideTab(c *ui.Context) {
	t := c.Theme()
	a.ensureInside()
	in := &a.Inside

	if in.ModelErr != "" && in.Net == nil {
		ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
			ui.Text(c, "Inside the network unavailable").FontSize(18).Bold()
			ui.Text(c, in.ModelErr).FontSize(13).TextColor(t.TextMuted)
		})
		return
	}

	idx := int(math.Round(in.PhotoIndex))
	if idx >= len(a.TestDigits) {
		idx = max(0, len(a.TestDigits)-1)
	}

	ui.Row(c).Fill().Gap(20).Children(func() {
		// Left controls & math explanation
		ui.Scroll(c).Width(330).FillHeight().Children(func() {
			ui.Column(c).FillWidth().Gap(10).Children(func() {
				ui.Text(c, "Inside the network").FontSize(18).Bold()
				ui.Text(c, "Inspect the weights, bias, weighted sum z, activation, and softmax step by step for a single test photo.").
					FontSize(12).TextColor(t.TextMuted)

				sectionTitle(c, "Input photo")
				ui.Textf(c, "Test photo #%d", idx).FontSize(12)
				if ui.Slider(c, &in.PhotoIndex, 0, float64(max(1, len(a.TestPhotos)-1))).FillWidth().Changed() {
					in.recompute(a.TestPhotos)
				}

				ui.Row(c).Gap(8).FillWidth().Children(func() {
					if ui.Button(c, "Random").Grow(1).Clicked() && len(a.TestPhotos) > 0 {
						in.PhotoIndex = float64(rand.IntN(len(a.TestPhotos)))
						in.recompute(a.TestPhotos)
					}
					if ui.Button(c, "Next mistake").Grow(1).Clicked() && len(a.TestPhotos) > 0 {
						in.jumpToNextMistake(a.TestPhotos, a.TestDigits)
					}
				})

				if in.PhotoBmp != nil && len(a.TestDigits) > 0 && in.Activations != nil {
					last := in.Activations[len(in.Activations)-1]
					pred, bestP := argmaxRow(last, 0)
					ui.Row(c).Gap(10).AlignItems(ui.Center).Children(func() {
						ui.Image(c, in.PhotoBmp).Width(72).Height(72).Border(1, t.Border).Radius(4)
						ui.Column(c).Gap(4).Children(func() {
							ui.Textf(c, "True: %d  ·  Pred: %d", a.TestDigits[idx], pred).FontSize(14).Bold()
							ui.Textf(c, "Confidence: %.1f%%", bestP*100).FontSize(12).TextColor(t.TextMuted)
						})
					})
				}

				sectionTitle(c, "Layer to inspect")
				ui.Row(c).Gap(6).Children(func() {
					for l := range in.Net.Weights {
						lbl := fmt.Sprintf("Layer %d", l+1)
						if l == len(in.Net.Weights)-1 {
							lbl = "Output"
						}
						if l == in.LayerIndex {
							if ui.PrimaryButton(c, lbl).Clicked() {
								in.LayerIndex = l
								in.recompute(a.TestPhotos)
							}
						} else {
							if ui.Button(c, lbl).Clicked() {
								in.LayerIndex = l
								in.recompute(a.TestPhotos)
							}
						}
					}
				})

				if in.LayerIndex == len(in.Net.Weights)-1 {
					a.pickable(c, "softmax", func() {
						ui.Textf(c, "Softmax temperature T = %.2f", in.Temperature).FontSize(12)
						if ui.Slider(c, &in.Temperature, 0.1, 4.0).FillWidth().Changed() {
							in.recompute(a.TestPhotos)
						}
					})
				}

				sectionTitle(c, "Neuron math (hover a column)")
				if in.HoveredCol >= 0 && in.HoveredCol < len(in.Logits) {
					j := in.HoveredCol
					bias := in.Net.Biases[in.LayerIndex][j]
					z := in.Logits[j]
					act := in.Activations[in.LayerIndex+1].At(0, j)
					ui.Column(c).Padding(10).Gap(4).Background(t.Surface).Border(1, t.Border).Radius(6).Children(func() {
						ui.Textf(c, "Neuron #%d", j).FontSize(13).Bold()
						ui.Textf(c, "bias b = %+.4f", bias).FontSize(12)
						ui.Textf(c, "weighted sum z = Σ(x·w) + b = %+.4f", z).FontSize(12)
						if in.LayerIndex == len(in.Net.Weights)-1 && j < len(in.Probs) {
							ui.Textf(c, "shifted (z - max)/T = %+.4f", in.Shifted[j]).FontSize(12)
							ui.Textf(c, "exp(shifted) = %.4f", in.ExpVals[j]).FontSize(12)
							ui.Textf(c, "prob = exp / Σexp = %.2f%%", in.Probs[j]*100).FontSize(12).Bold().TextColor(t.Accent)
						} else {
							ui.Textf(c, "activation (%s) = %.4f", in.Net.Activation, act).FontSize(12).Bold().TextColor(t.Accent)
						}
					})
				} else {
					ui.Text(c, "Move the pointer over the weight matrix or neuron cells on the right.").
						FontSize(12).TextColor(t.TextMuted)
				}
			})
		})

		// Right matrix + aligned math strips
		ui.Scroll(c).Grow(1).FillHeight().Children(func() {
			if in.WeightBmp == nil || len(in.Logits) == 0 {
				return
			}
			nCols := len(in.Logits)
			matW := max(260, a.contentWidth(c)-330-28)
			const matH = float32(280)

			ui.Column(c).FillWidth().Gap(10).PaddingBottom(20).Children(func() {
				r, cols := in.Net.Weights[in.LayerIndex].Dims()
				ui.Textf(c, "Weight matrix W%d (%d inputs × %d neurons)", in.LayerIndex+1, r, cols).FontSize(13).Bold()

				wBox := ui.Box(c).
					Width(matW).
					Height(matH).
					Border(1, t.Border).
					Radius(4).
					Draw(func(p *ui.Painter, rect ui.Rect) {
						p.Image(in.WeightBmp, rect, ui.FillBox)
						if in.HoveredCol >= 0 && in.HoveredCol < nCols {
							cw := rect.W / float32(nCols)
							hx := rect.X + float32(in.HoveredCol)*cw
							p.Fill(ui.Rect{X: hx, Y: rect.Y, W: cw, H: rect.H}, ui.RGBA(255, 255, 255, 0.14), 0)
						}
					})
				if px, _, ok := wBox.PointerPosition(); ok {
					col := int(px / (matW / float32(nCols)))
					if col >= 0 && col < nCols {
						in.HoveredCol = col
					}
				}

				drawStrip(c, "Bias (b)", in.Net.Biases[in.LayerIndex], matW, &in.HoveredCol)
				drawStrip(c, "Weighted sum (z)", in.Logits, matW, &in.HoveredCol)

				actRow := make([]float64, nCols)
				actMat := in.Activations[in.LayerIndex+1]
				for j := range nCols {
					actRow[j] = actMat.At(0, j)
				}
				if in.LayerIndex == len(in.Net.Weights)-1 && len(in.Probs) == nCols {
					drawStrip(c, "Shifted (z-max)/T", in.Shifted, matW, &in.HoveredCol)
					drawStrip(c, "Exp", in.ExpVals, matW, &in.HoveredCol)
					drawStrip(c, "Probability (p)", in.Probs, matW, &in.HoveredCol)
				} else {
					drawStrip(c, "Activation (a)", actRow, matW, &in.HoveredCol)
				}
			})
		})
	})
}

func drawStrip(c *ui.Context, label string, vals []float64, width float32, hovered *int) {
	t := c.Theme()
	n := len(vals)
	if n == 0 {
		return
	}
	maxAbs := 1e-6
	for _, v := range vals {
		if av := math.Abs(v); av > maxAbs {
			maxAbs = av
		}
	}
	ui.Column(c).Gap(3).Children(func() {
		ui.Text(c, label).FontSize(11).TextColor(t.TextMuted)
		strip := ui.Box(c).
			Width(width).
			Height(24).
			Border(1, t.Border).
			Radius(3).
			Draw(func(p *ui.Painter, rect ui.Rect) {
				cw := rect.W / float32(n)
				for j, v := range vals {
					col := divergingColor(v / maxAbs)
					ucol := ui.RGBA(col.R, col.G, col.B, 1.0)
					cell := ui.Rect{X: rect.X + float32(j)*cw, Y: rect.Y, W: max(1, cw-1), H: rect.H}
					p.Fill(cell, ucol, 0)
					if j == *hovered {
						p.Fill(cell, ui.RGBA(255, 255, 255, 0.25), 0)
					}
				}
			})
		if px, _, ok := strip.PointerPosition(); ok {
			col := int(px / (width / float32(n)))
			if col >= 0 && col < n {
				*hovered = col
			}
		}
	})
}

func (in *InsideState) jumpToNextMistake(testPhotos [][]uint8, testDigits []int) {
	if in.Net == nil || len(testPhotos) == 0 {
		return
	}
	X := data.Normalize(testPhotos)
	P := in.Net.Predict(X)
	start := int(math.Round(in.PhotoIndex)) + 1
	for off := range len(testPhotos) {
		i := (start + off) % len(testPhotos)
		pred, _ := argmaxRow(P, i)
		if pred != testDigits[i] {
			in.PhotoIndex = float64(i)
			in.recompute(testPhotos)
			return
		}
	}
}

func argmaxRow(M *mat.Dense, row int) (int, float64) {
	_, c := M.Dims()
	best := 0
	bestV := M.At(row, 0)
	for j := 1; j < c; j++ {
		if v := M.At(row, j); v > bestV {
			bestV = v
			best = j
		}
	}
	return best, bestV
}
