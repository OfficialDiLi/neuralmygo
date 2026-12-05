package ui

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"sync"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/chart"
	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/nn"
)

var digitPalette = [10]ui.Color{
	ui.RGBA(31, 119, 180, 0.9),
	ui.RGBA(255, 127, 14, 0.9),
	ui.RGBA(44, 160, 44, 0.9),
	ui.RGBA(214, 39, 40, 0.9),
	ui.RGBA(148, 103, 189, 0.9),
	ui.RGBA(140, 86, 75, 0.9),
	ui.RGBA(227, 119, 194, 0.9),
	ui.RGBA(127, 127, 127, 0.9),
	ui.RGBA(188, 189, 34, 0.9),
	ui.RGBA(23, 190, 207, 0.9),
}

// EvalState holds controls and async evaluation results for Tab 3 (Evaluation).
type EvalState struct {
	Noise     float64
	Rotation  float64
	Thickness float64
	Threshold float64
	ChartMode string // "Confusion matrix" or "2D point map"

	NeedsRefresh bool
	ModelErr     string

	mu            sync.RWMutex
	gen           int64
	Net           *nn.NeuralNetwork
	Probs         *mat.Dense
	NoiseCurve    nn.RobustnessCurve
	RotCurve      nn.RobustnessCurve
	HasCurves     bool
	PCAPoints     [][2]float64
	PCAInputs     *mat.Dense
	PCADigits     []int
	PCAPred       []int
	SelectedPoint int
	HoveredCell   [2]int
}

func newEvalState() EvalState {
	return EvalState{
		ChartMode:     "Confusion matrix",
		NeedsRefresh:  true,
		SelectedPoint: -1,
		HoveredCell:   [2]int{-1, -1},
	}
}

func (a *App) ensureEval() {
	if !a.Eval.NeedsRefresh {
		return
	}
	a.Eval.NeedsRefresh = false
	if !a.PhotosLoaded {
		a.Eval.ModelErr = "Download photos in Tab 1 · Data first."
		return
	}
	if _, err := os.Stat(a.Paths.ModelFile); os.IsNotExist(err) {
		a.Eval.Net = nil
		a.Eval.ModelErr = "No trained model found. Train a network in Tab 2 first."
		return
	}
	net, err := nn.Load(a.Paths.ModelFile)
	if err != nil {
		a.Eval.ModelErr = err.Error()
		return
	}
	a.Eval.ModelErr = ""
	a.Eval.Net = net
	a.recomputeEval(true)
}

func (a *App) recomputeEval(withCurves bool) {
	ev := &a.Eval
	if ev.Net == nil || len(a.TestPhotos) == 0 {
		return
	}
	net := ev.Net.Clone()
	photos := a.TestPhotos
	digits := a.TestDigits
	noise := ev.Noise
	rot := ev.Rotation
	thick := int(math.Round(ev.Thickness))

	ev.mu.Lock()
	ev.gen++
	myGen := ev.gen
	ev.mu.Unlock()

	go func() {
		X, P := nn.TestOn(net, photos, noise, rot, thick)

		// Compute 2D PCA on penultimate activations (up to 1000 photos).
		limit := min(len(photos), 1000)
		var subX *mat.Dense
		if limit == len(photos) {
			subX = X
		} else {
			_, cols := X.Dims()
			subX = mat.NewDense(limit, cols, nil)
			for i := range limit {
				for j := range cols {
					subX.Set(i, j, X.At(i, j))
				}
			}
		}
		acts := net.Forward(subX)
		feat := acts[max(0, len(acts)-2)]
		pts := nn.PCA2D(feat)

		preds := make([]int, limit)
		last := acts[len(acts)-1]
		_, outC := last.Dims()
		for i := range limit {
			best, bestV := 0, last.At(i, 0)
			for j := 1; j < outC; j++ {
				if v := last.At(i, j); v > bestV {
					bestV = v
					best = j
				}
			}
			preds[i] = best
		}

		var nCurve, rCurve nn.RobustnessCurve
		if withCurves {
			nCurve, rCurve = nn.Robustness(net, photos, digits)
		}

		ev.mu.Lock()
		if myGen == ev.gen {
			ev.Probs = P
			ev.PCAPoints = pts
			ev.PCAInputs = subX
			ev.PCADigits = digits[:limit]
			ev.PCAPred = preds
			if withCurves {
				ev.NoiseCurve = nCurve
				ev.RotCurve = rCurve
				ev.HasCurves = true
			}
		}
		ev.mu.Unlock()
		a.updateUI(nil)
	}()
}

func (a *App) viewEvaluationTab(c *ui.Context) {
	t := c.Theme()
	a.ensureEval()
	ev := &a.Eval

	if ev.ModelErr != "" && ev.Net == nil {
		ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
			ui.Text(c, "Evaluation unavailable").FontSize(18).Bold()
			ui.Text(c, ev.ModelErr).FontSize(13).TextColor(t.TextMuted)
		})
		return
	}

	ev.mu.RLock()
	P := ev.Probs
	hasCurves := ev.HasCurves
	nCurve := ev.NoiseCurve
	rCurve := ev.RotCurve
	pcaPts := ev.PCAPoints
	pcaDigits := ev.PCADigits
	pcaPred := ev.PCAPred
	ev.mu.RUnlock()

	var acc float64
	var loss, avgConf float64
	var errors, veryConfErrors, abstained, total int
	var confMat [10][10]int
	if P != nil && len(a.TestDigits) > 0 {
		var cols int
		total, cols = P.Dims()
		correct := 0
		for i := range total {
			best, bestP := 0, P.At(i, 0)
			for j := 1; j < cols; j++ {
				if v := P.At(i, j); v > bestP {
					bestP = v
					best = j
				}
			}
			avgConf += bestP
			if bestP < ev.Threshold {
				abstained++
				continue
			}
			confMat[a.TestDigits[i]][best]++
			if best == a.TestDigits[i] {
				correct++
			} else {
				errors++
				if bestP > 0.90 {
					veryConfErrors++
				}
			}
		}
		if total-abstained > 0 {
			acc = float64(correct) / float64(total-abstained)
		}
		if total > 0 {
			avgConf /= float64(total)
		}
		loss = nn.Loss(P, oneHotSlice(a.TestDigits))
	}

	ui.Row(c).Fill().Gap(20).Children(func() {
		// Left control column
		ui.Scroll(c).Width(330).FillHeight().Children(func() {
			ui.Column(c).FillWidth().Gap(10).Children(func() {
				ui.Text(c, "Evaluation on the test set").FontSize(18).Bold()
				accStr := "-"
				if P != nil {
					accStr = fmt.Sprintf("%.1f%%", acc*100)
				}
				ui.Text(c, accStr).FontSize(36).Bold().TextColor(t.Accent)
				if P != nil {
					ui.Textf(c, "%d test photos · %d abstained", total, abstained).FontSize(12).TextColor(t.TextMuted)
				}

				ui.Row(c).Gap(8).Children(func() {
					metricTile(c, "Loss", fmt.Sprintf("%.3f", loss))
					metricTile(c, "Avg confidence", fmt.Sprintf("%.1f%%", avgConf*100))
				})
				ui.Row(c).Gap(8).Children(func() {
					metricTile(c, "Errors", fmt.Sprintf("%d", errors))
					metricTile(c, "Confident errors (>90%)", fmt.Sprintf("%d", veryConfErrors))
				})

				sectionTitle(c, "Spoil the test photos")
				ui.Textf(c, "Gaussian noise: σ = %.2f", ev.Noise).FontSize(12)
				if ui.Slider(c, &ev.Noise, 0.0, 0.6).FillWidth().Changed() {
					a.recomputeEval(false)
				}

				ui.Textf(c, "Rotation: %+.0f°", ev.Rotation).FontSize(12)
				if ui.Slider(c, &ev.Rotation, -45.0, 45.0).FillWidth().Changed() {
					a.recomputeEval(false)
				}

				thickLabels := map[int]string{-2: "very thin", -1: "thin", 0: "normal", 1: "thick", 2: "very thick"}
				tInt := int(math.Round(ev.Thickness))
				ui.Textf(c, "Stroke thickness: %s", thickLabels[tInt]).FontSize(12)
				if ui.Slider(c, &ev.Thickness, -2.0, 2.0).FillWidth().Changed() {
					a.recomputeEval(false)
				}

				sectionTitle(c, "Confidence threshold")
				ui.Textf(c, "Say \"I don't know\" below %.0f%%", ev.Threshold*100).FontSize(12)
				ui.Slider(c, &ev.Threshold, 0.0, 0.95).FillWidth()

				sectionTitle(c, "Main chart")
				ui.Select(c, &ev.ChartMode, []string{"Confusion matrix", "2D point map"}).FillWidth()
			})
		})

		// Right visualization area
		ui.Scroll(c).Grow(1).FillHeight().Children(func() {
			ui.Column(c).FillWidth().Gap(16).PaddingRight(12).PaddingBottom(20).Children(func() {
				if ev.ChartMode == "Confusion matrix" {
					a.pickable(c, "confusion matrix", func() {
						ui.Text(c, "Confusion matrix (rows = true digit, cols = predicted digit)").FontSize(13).Bold()
						drawConfusionMatrix(c, confMat, &ev.HoveredCell)
					})
					if ev.HoveredCell[0] >= 0 && ev.HoveredCell[1] >= 0 {
						r, col := ev.HoveredCell[0], ev.HoveredCell[1]
						ui.Textf(c, "True %d → Predicted %d: %d photos", r, col, confMat[r][col]).FontSize(12).TextColor(t.TextMuted)
					}
				} else {
					a.pickable(c, "pca", func() {
						ui.Text(c, "2D point map (PCA of penultimate layer, colored by true digit)").FontSize(13).Bold()
						drawPCAMap(c, pcaPts, pcaDigits, pcaPred, &ev.SelectedPoint)
					})
					if ev.SelectedPoint >= 0 && ev.SelectedPoint < len(pcaDigits) {
						idx := ev.SelectedPoint
						ui.Textf(c, "Selected test photo #%d: true %d, predicted %d", idx, pcaDigits[idx], pcaPred[idx]).
							FontSize(12).TextColor(t.TextMuted)
					}
				}

				if hasCurves {
					ui.Row(c).FillWidth().Gap(16).Wrap().Children(func() {
						ui.Column(c).Grow(1).MinWidth(260).Gap(6).Children(func() {
							ui.Text(c, "Robustness vs. Gaussian noise (σ)").FontSize(13).Bold()
							drawRobustnessChart(c, nCurve, 0, 0.6)
						})
						ui.Column(c).Grow(1).MinWidth(260).Gap(6).Children(func() {
							ui.Text(c, "Robustness vs. Rotation (°)").FontSize(13).Bold()
							drawRobustnessChart(c, rCurve, -45, 45)
						})
					})
				}
			})
		})
	})
}

func drawConfusionMatrix(c *ui.Context, mat [10][10]int, hovered *[2]int) {
	maxVal := 1
	for r := range 10 {
		for col := range 10 {
			if mat[r][col] > maxVal {
				maxVal = mat[r][col]
			}
		}
	}
	const cellSize = 36
	const side = 10 * cellSize
	el := ui.Box(c).
		Width(side).
		Height(side).
		Draw(func(p *ui.Painter, rect ui.Rect) {
			for r := range 10 {
				for col := range 10 {
					v := mat[r][col]
					frac := float64(v) / float64(maxVal)
					colFill := ui.RGBA(32, 36, 44, 1.0)
					if v > 0 {
						if r == col {
							colFill = ui.RGBA(77, 163, 255, float32(0.25+0.75*frac))
						} else {
							colFill = ui.RGBA(224, 93, 111, float32(0.25+0.75*frac))
						}
					}
					cellRect := ui.Rect{
						X: rect.X + float32(col*cellSize),
						Y: rect.Y + float32(r*cellSize),
						W: cellSize - 2,
						H: cellSize - 2,
					}
					p.Fill(cellRect, colFill, 4)
					if v > 0 {
						p.RichText(cellRect.X+6, cellRect.Y+10, cellSize-8, ui.Span{
							Text: fmt.Sprintf("%d", v),
							Size: 11,
						})
					}
				}
			}
		})
	if px, py, ok := el.PointerPosition(); ok {
		col := int(px) / cellSize
		r := int(py) / cellSize
		if r >= 0 && r < 10 && col >= 0 && col < 10 {
			*hovered = [2]int{r, col}
		}
	}
}

func drawPCAMap(c *ui.Context, pts [][2]float64, digits, preds []int, selected *int) {
	if len(pts) == 0 {
		return
	}
	minX, maxX := pts[0][0], pts[0][0]
	minY, maxY := pts[0][1], pts[0][1]
	for _, pt := range pts {
		if pt[0] < minX {
			minX = pt[0]
		}
		if pt[0] > maxX {
			maxX = pt[0]
		}
		if pt[1] < minY {
			minY = pt[1]
		}
		if pt[1] > maxY {
			maxY = pt[1]
		}
	}
	xScale := chart.NewLinear(minX-0.5, maxX+0.5).Nice(4)
	yScale := chart.NewLinear(minY-0.5, maxY+0.5).Nice(4)

	chart.Plot(c, chart.Axes{Left: yScale.Ticks(4), Bottom: xScale.Ticks(4)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			for i, pt := range pts {
				fx := float32(xScale.At(pt[0]))
				fy := float32(yScale.At(pt[1]))
				cx, cy := chart.X(r, fx), chart.Y(r, fy)
				col := digitPalette[digits[i]%10]
				rad := float32(3.5)
				if i < len(preds) && preds[i] != digits[i] {
					rad = 5.0
				}
				if i == *selected {
					p.Fill(ui.Rect{X: cx - rad - 2, Y: cy - rad - 2, W: (rad + 2) * 2, H: (rad + 2) * 2}, ui.RGBA(255, 255, 255, 1), rad+2)
				}
				p.Fill(ui.Rect{X: cx - rad, Y: cy - rad, W: rad * 2, H: rad * 2}, col, rad)
			}
		})
		if area.Clicked() {
			if px, py, ok := area.PointerPosition(); ok {
				// Find nearest point in normalized [0..1] plot coords.
				bestIdx := -1
				bestDist := math.MaxFloat64
				for i, pt := range pts {
					fx := xScale.At(pt[0])
					fy := yScale.At(pt[1])
					// Approximate area size via normalized distance
					d := math.Hypot(float64(fx)*400-float64(px), (1-float64(fy))*300-float64(py))
					if d < bestDist {
						bestDist = d
						bestIdx = i
					}
				}
				if bestIdx >= 0 {
					*selected = bestIdx
				}
			}
		}
	}).Height(320).Gap(8).FillWidth()
}

func drawRobustnessChart(c *ui.Context, curve nn.RobustnessCurve, xLo, xHi float64) {
	if len(curve.Values) == 0 {
		return
	}
	xScale := chart.NewLinear(xLo, xHi).Nice(4)
	yScale := chart.NewLinear(0, 100)
	chart.Plot(c, chart.Axes{Left: yScale.Ticks(5), Bottom: xScale.Ticks(4)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			xs := make([]float32, len(curve.Values))
			ys := make([]float32, len(curve.Values))
			for i := range curve.Values {
				xs[i] = float32(xScale.At(curve.Values[i]))
				ys[i] = float32(yScale.At(curve.Accuracies[i] * 100))
			}
			p.StrokePath(chart.Line(r, xs, ys, chart.CurveLinear), 2.2, colorTrainBlue)
		})
	}).Height(170).Gap(8).FillWidth()
}

func oneHotSlice(digits []int) *mat.Dense {
	r := len(digits)
	raw := make([]float64, r*10)
	for i, d := range digits {
		if d >= 0 && d < 10 {
			raw[i*10+d] = 1.0
		}
	}
	return mat.NewDense(r, 10, raw)
}

var _ = rand.IntN
