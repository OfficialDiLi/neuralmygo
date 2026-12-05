package ui

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"math"
	"sync"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/chart"

	"neuralmygo/internal/data"
	"neuralmygo/internal/nn"
)

var (
	colorTrainBlue   = ui.RGBA(77, 163, 255, 1.0)
	colorValOrange   = ui.RGBA(255, 179, 71, 1.0)
	colorBatchFaint  = ui.RGBA(77, 163, 255, 0.28)
	colorGreenMetric = ui.RGBA(92, 214, 141, 1.0)
)

// TrainingState holds controls and live snapshot state for Tab 2 (Training).
type TrainingState struct {
	// Architecture (applied on New Network)
	Layer1     float64
	Layer2     float64
	Activation string
	InitScale  float64

	// Optimization & augmentation (read live at every epoch)
	Epochs     float64
	LR         float64
	Cosine     bool
	Momentum   float64
	L2         float64
	Dropout    float64
	Batch      float64
	Noise      float64
	Rotation   float64
	Shift      float64
	SlowMotion float64

	mu               sync.RWMutex
	Trainer          *nn.Trainer
	Snapshot         *nn.TrainingSnapshot
	FirstLayerBitmap *ui.Bitmap
	Running          bool
	Paused           bool
	Status           string
	cancel           context.CancelFunc

	// Reusable MinMax buffers for batch loss downsampling
	minMaxX []float32
	minMaxY []float32
}

func newTrainingState() TrainingState {
	return TrainingState{
		Layer1:     64,
		Layer2:     32,
		Activation: "relu",
		InitScale:  1.0,
		Epochs:     60,
		LR:         0.05,
		Cosine:     true,
		Momentum:   0.9,
		L2:         1e-4,
		Dropout:    0.0,
		Batch:      32,
		Noise:      0.0,
		Rotation:   12,
		Shift:      2,
		SlowMotion: 0.0,
	}
}

func (tr *TrainingState) hiddenLayers() []int {
	var h []int
	if int(tr.Layer1) > 0 {
		h = append(h, int(tr.Layer1))
	}
	if int(tr.Layer2) > 0 {
		h = append(h, int(tr.Layer2))
	}
	return h
}

func (tr *TrainingState) liveParams(lrOverride float64) nn.TrainParams {
	return nn.TrainParams{
		LR:       lrOverride,
		Noise:    tr.Noise,
		Batch:    max(1, int(tr.Batch)),
		Momentum: tr.Momentum,
		L2:       tr.L2,
		Dropout:  tr.Dropout,
		Rotation: tr.Rotation,
		Shift:    int(tr.Shift),
	}
}

func (a *App) viewTrainingTab(c *ui.Context) {
	t := c.Theme()
	tr := &a.Training

	tr.mu.RLock()
	running := tr.Running
	paused := tr.Paused
	status := tr.Status
	snap := tr.Snapshot
	firstBmp := tr.FirstLayerBitmap
	hasTrainer := tr.Trainer != nil
	tr.mu.RUnlock()

	ui.Row(c).Fill().Gap(20).Children(func() {
		// Left control column
		ui.Scroll(c).Width(330).FillHeight().Children(func() {
			ui.Column(c).FillWidth().Gap(10).Children(func() {
				ui.Text(c, "Training").FontSize(18).Bold()

				// Run buttons
				ui.Row(c).Gap(8).FillWidth().Children(func() {
					if !running {
						btn := ui.PrimaryButton(c, "Start training").Grow(1)
						if !a.PhotosLoaded || a.Data.Downloading {
							btn = btn.Disabled(true)
						}
						if btn.Clicked() {
							a.startTraining()
						}
					} else {
						label := "Pause"
						if paused {
							label = "Resume"
						}
						if ui.PrimaryButton(c, label).Grow(1).Clicked() {
							tr.mu.Lock()
							tr.Paused = !tr.Paused
							tr.mu.Unlock()
						}
						if ui.Button(c, "Stop").Clicked() {
							a.stopTraining()
						}
					}
				})

				if ui.Button(c, "New network").FillWidth().Disabled(running || !a.PhotosLoaded).Clicked() {
					a.resetTrainer()
				}
				if status != "" {
					ui.Text(c, status).FontSize(12).TextColor(t.TextMuted)
				}

				sectionTitle(c, "Architecture (next New network)")
				ui.Row(c).Gap(8).Children(func() {
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						ui.Text(c, "Layer 1").FontSize(11).TextColor(t.TextMuted)
						ui.NumberInput(c, &tr.Layer1, 4, 512, 8)
					})
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						ui.Text(c, "Layer 2 (0=off)").FontSize(11).TextColor(t.TextMuted)
						ui.NumberInput(c, &tr.Layer2, 0, 512, 8)
					})
				})
				ui.Row(c).Gap(8).Children(func() {
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						a.pickable(c, "activation", func() {
							ui.Text(c, "Activation").FontSize(11).TextColor(t.TextMuted)
							ui.Select(c, &tr.Activation, []string{"relu", "leaky relu", "sigmoid", "tanh"}).FillWidth()
						})
					})
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						ui.Text(c, "Init scale").FontSize(11).TextColor(t.TextMuted)
						ui.NumberInput(c, &tr.InitScale, 0.1, 3.0, 0.1)
					})
				})

				sectionTitle(c, "Optimization (live)")
				ui.Row(c).Gap(8).Children(func() {
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						ui.Text(c, "Epochs").FontSize(11).TextColor(t.TextMuted)
						ui.NumberInput(c, &tr.Epochs, 1, 300, 5)
					})
					ui.Column(c).Grow(1).Gap(2).Children(func() {
						ui.Text(c, "Batch size").FontSize(11).TextColor(t.TextMuted)
						ui.NumberInput(c, &tr.Batch, 4, 256, 4)
					})
				})
				a.pickable(c, "learning rate", func() {
					ui.Textf(c, "Learning rate: %.3f", tr.LR).FontSize(12)
					ui.Slider(c, &tr.LR, 0.001, 0.5).FillWidth()
				})
				a.pickable(c, "cosine", func() {
					ui.Checkbox(c, &tr.Cosine, "Cosine LR schedule")
				})

				a.pickable(c, "momentum", func() {
					ui.Textf(c, "Momentum: %.2f", tr.Momentum).FontSize(12)
					ui.Slider(c, &tr.Momentum, 0.0, 0.99).FillWidth()
				})

				a.pickable(c, "dropout", func() {
					ui.Textf(c, "Dropout: %.0f%%", tr.Dropout*100).FontSize(12)
					ui.Slider(c, &tr.Dropout, 0.0, 0.6).FillWidth()
				})

				sectionTitle(c, "Photos & Speed (live)")
				ui.Textf(c, "Noise sigma: %.2f", tr.Noise).FontSize(12)
				ui.Slider(c, &tr.Noise, 0.0, 0.6).FillWidth()

				a.pickable(c, "data augmentation", func() {
					ui.Textf(c, "Rotation: ±%.0f°", tr.Rotation).FontSize(12)
					ui.Slider(c, &tr.Rotation, 0.0, 45.0).FillWidth()
				})

				ui.Textf(c, "Slow motion: %.1fs", tr.SlowMotion).FontSize(12)
				ui.Slider(c, &tr.SlowMotion, 0.0, 2.0).FillWidth()
			})
		})

		// Right dashboard & charts
		ui.Scroll(c).Grow(1).FillHeight().Children(func() {
			if !a.PhotosLoaded {
				ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
					ui.Text(c, "Download photos first").FontSize(18).Bold()
					ui.Text(c, "Go to Tab 1 · Data to download MNIST before training.").FontSize(13).TextColor(t.TextMuted)
				})
				return
			}
			if !hasTrainer || snap == nil || len(snap.History.ValAcc) == 0 {
				ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
					ui.Text(c, "Ready to train").FontSize(18).Bold()
					ui.Text(c, "Click \"Start training\" to watch loss, accuracy, gradients, and weight distributions live.").
						FontSize(13).TextColor(t.TextMuted)
				})
				return
			}

			h := snap.History
			lastIdx := len(h.ValAcc) - 1
			ui.Column(c).FillWidth().Gap(16).PaddingBottom(20).Children(func() {
				// Top KPI row
				ui.Row(c).FillWidth().Gap(10).Wrap().Children(func() {
					metricTile(c, "Epoch", fmt.Sprintf("%d", len(h.ValAcc)))
					metricTile(c, "LR", fmt.Sprintf("%.4f", h.LR[lastIdx]))
					metricTile(c, "Train loss", fmt.Sprintf("%.4f", h.TrainLoss[lastIdx]))
					metricTile(c, "Val loss", fmt.Sprintf("%.4f", h.ValLoss[lastIdx]))
					metricTile(c, "Train acc", fmt.Sprintf("%.1f%%", h.TrainAcc[lastIdx]*100))
					metricTile(c, "Val acc", fmt.Sprintf("%.1f%%", h.ValAcc[lastIdx]*100))
				})

				// Loss & Accuracy row
				ui.Row(c).FillWidth().Gap(16).Wrap().Children(func() {
					ui.Column(c).Grow(1).MinWidth(320).Gap(6).Children(func() {
						ui.Text(c, "Loss (batch faint, train blue, val orange)").FontSize(13).Bold()
						tr.drawLossChart(c, h)
					})
					ui.Column(c).Grow(1).MinWidth(320).Gap(6).Children(func() {
						ui.Text(c, "Accuracy (%) (train blue, val orange)").FontSize(13).Bold()
						tr.drawAccuracyChart(c, h)
					})
				})

				// Gradients & First-layer weights
				ui.Row(c).FillWidth().Gap(16).Wrap().AlignItems(ui.Start).Children(func() {
					ui.Column(c).Grow(1).MinWidth(320).Gap(6).Children(func() {
						a.pickable(c, "gradient norm", func() {
							ui.Text(c, "Gradient norm per layer").FontSize(13).Bold()
							tr.drawGradientChart(c, h)
						})
					})
					if firstBmp != nil {
						ui.Column(c).Gap(6).Children(func() {
							ui.Text(c, "First layer weights (28×28)").FontSize(13).Bold()
							ui.Image(c, firstBmp).Width(200).Height(200).Border(1, t.Border).Radius(4)
						})
					}
				})

				// Weight Gaussians
				ui.Column(c).FillWidth().Gap(6).Children(func() {
					ui.Text(c, "Weight distributions (initial dashed vs. current solid)").FontSize(13).Bold()
					ui.Row(c).FillWidth().Gap(12).Children(func() {
						for l := range snap.Weights {
							ui.Column(c).Grow(1).Gap(4).Children(func() {
								mean, std := matrixStats(snap.Weights[l])
								ui.Textf(c, "Layer %d (μ=%.3f, σ=%.3f)", l+1, mean, std).FontSize(11).TextColor(t.TextMuted)
								drawGaussianChart(c, snap.InitialWeights[l], snap.Weights[l])
							})
						}
					})
				})
			})
		})
	})
}

func (tr *TrainingState) drawLossChart(c *ui.Context, h nn.History) {
	maxEp := max(1.0, float64(len(h.ValLoss)))
	maxLoss := 0.5
	for _, v := range h.BatchLoss {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		if v > maxLoss {
			maxLoss = v
		}
	}
	for _, v := range h.ValLoss {
		if !math.IsNaN(v) && !math.IsInf(v, 0) && v > maxLoss {
			maxLoss = v
		}
	}
	maxLoss = min(maxLoss*1.05, 10.0)

	xScale := chart.NewLinear(0, maxEp).Nice(4)
	yScale := chart.NewLinear(0, maxLoss).Nice(4)

	chart.Plot(c, chart.Axes{Left: yScale.Ticks(4), Bottom: xScale.Ticks(4)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			if len(h.BatchX) > 1 {
				bxs := make([]float32, len(h.BatchX))
				bys := make([]float32, len(h.BatchLoss))
				for i := range h.BatchX {
					bxs[i] = float32(xScale.At(h.BatchX[i]))
					bys[i] = float32(yScale.At(h.BatchLoss[i]))
				}
				pxWidth := max(10, int(math.Ceil(float64(r.W*p.Scale()))))
				tr.minMaxX, tr.minMaxY = chart.MinMax(tr.minMaxX, tr.minMaxY, bxs, bys, pxWidth)
				p.StrokePath(chart.Line(r, tr.minMaxX, tr.minMaxY, chart.CurveLinear), 1, colorBatchFaint)
			}
			strokeEpochSeries(p, r, xScale, yScale, h.TrainLoss, 2, colorTrainBlue)
			strokeEpochSeries(p, r, xScale, yScale, h.ValLoss, 2.2, colorValOrange)
		})
	}).Height(190).Gap(8).FillWidth()
}

func (tr *TrainingState) drawAccuracyChart(c *ui.Context, h nn.History) {
	maxEp := max(1.0, float64(len(h.ValAcc)))
	xScale := chart.NewLinear(1, max(2.0, maxEp)).Nice(4)
	yScale := chart.NewLinear(0, 100)

	chart.Plot(c, chart.Axes{Left: yScale.Ticks(5), Bottom: xScale.Ticks(4)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			trainPct := make([]float64, len(h.TrainAcc))
			valPct := make([]float64, len(h.ValAcc))
			for i := range h.TrainAcc {
				trainPct[i] = h.TrainAcc[i] * 100
				valPct[i] = h.ValAcc[i] * 100
			}
			strokeEpochSeries(p, r, xScale, yScale, trainPct, 2, colorTrainBlue)
			strokeEpochSeries(p, r, xScale, yScale, valPct, 2.2, colorValOrange)
		})
	}).Height(190).Gap(8).FillWidth()
}

func (tr *TrainingState) drawGradientChart(c *ui.Context, h nn.History) {
	if len(h.Gradients) == 0 || len(h.Gradients[0]) == 0 {
		return
	}
	nLayers := len(h.Gradients[0])
	maxG := 1e-4
	for _, row := range h.Gradients {
		for _, v := range row {
			if !math.IsNaN(v) && !math.IsInf(v, 0) && v > maxG {
				maxG = v
			}
		}
	}
	xScale := chart.NewLinear(1, max(2.0, float64(len(h.Gradients)))).Nice(4)
	yScale := chart.NewLinear(0, maxG*1.1).Nice(4)
	palette := []ui.Color{colorTrainBlue, colorValOrange, colorGreenMetric, ui.RGBA(224, 93, 111, 255)}

	chart.Plot(c, chart.Axes{Left: yScale.Ticks(4), Bottom: xScale.Ticks(4)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			for l := range nLayers {
				series := make([]float64, len(h.Gradients))
				for ep := range h.Gradients {
					series[ep] = h.Gradients[ep][l]
				}
				strokeEpochSeries(p, r, xScale, yScale, series, 2, palette[l%len(palette)])
			}
		})
	}).Height(180).Gap(8).FillWidth()
}

func drawGaussianChart(c *ui.Context, initW, curW interface{ Dims() (int, int); At(int, int) float64 }) {
	mu0, s0 := matrixStats(initW)
	mu1, s1 := matrixStats(curW)
	span := max(0.05, max(s0, s1)*3.5)
	xScale := chart.NewLinear(-span, span).Nice(3)

	const pts = 48
	xs := make([]float32, pts)
	y0 := make([]float64, pts)
	y1 := make([]float64, pts)
	maxY := 1e-3
	for i := range pts {
		xv := -span + (2*span)*float64(i)/float64(pts-1)
		xs[i] = float32(xScale.At(xv))
		y0[i] = gaussianPDF(xv, mu0, s0)
		y1[i] = gaussianPDF(xv, mu1, s1)
		maxY = max(maxY, max(y0[i], y1[i]))
	}
	yScale := chart.NewLinear(0, maxY*1.1)

	chart.Plot(c, chart.Axes{Bottom: xScale.Ticks(3)}, func(area ui.Element) {
		area.Draw(func(p *ui.Painter, r ui.Rect) {
			ys0 := make([]float32, pts)
			ys1 := make([]float32, pts)
			for i := range pts {
				ys0[i] = float32(yScale.At(y0[i]))
				ys1[i] = float32(yScale.At(y1[i]))
			}
			p.StrokePath(chart.Line(r, xs, ys0, chart.CurveLinear), 1.5, ui.RGBA(140, 145, 160, 0.55))
			p.StrokePath(chart.Line(r, xs, ys1, chart.CurveLinear), 2.0, colorValOrange)
		})
	}).Height(110).Gap(4).FillWidth()
}

func strokeEpochSeries(p *ui.Painter, r ui.Rect, xScale, yScale chart.Linear, vals []float64, width float32, col ui.Color) {
	if len(vals) == 0 {
		return
	}
	xs := make([]float32, len(vals))
	ys := make([]float32, len(vals))
	for i, v := range vals {
		xs[i] = float32(xScale.At(float64(i + 1)))
		ys[i] = float32(yScale.At(v))
	}
	if len(vals) == 1 {
		// Single point: draw a small dot.
		cx, cy := chart.X(r, xs[0]), chart.Y(r, ys[0])
		p.Fill(ui.Rect{X: cx - 3, Y: cy - 3, W: 6, H: 6}, col, 3)
		return
	}
	p.StrokePath(chart.Line(r, xs, ys, chart.CurveLinear), width, col)
}

func gaussianPDF(x, mean, sigma float64) float64 {
	if sigma < 1e-12 {
		sigma = 1e-12
	}
	z := (x - mean) / sigma
	return math.Exp(-0.5*z*z) / (sigma * math.Sqrt(2*math.Pi))
}

func matrixStats(m interface{ Dims() (int, int); At(int, int) float64 }) (mean, std float64) {
	r, c := m.Dims()
	n := float64(r * c)
	if n == 0 {
		return 0, 0
	}
	var sum, sumSq float64
	for i := range r {
		for j := range c {
			v := m.At(i, j)
			sum += v
			sumSq += v * v
		}
	}
	mean = sum / n
	variance := max(0, sumSq/n-mean*mean)
	return mean, math.Sqrt(variance)
}

func buildFirstLayerBitmap(w interface{ Dims() (int, int); At(int, int) float64 }) *ui.Bitmap {
	rows, cols := w.Dims()
	if rows != data.ImageSize || cols == 0 {
		return nil
	}
	nShow := min(cols, 36)
	gridCols := 6
	gridRows := (nShow + gridCols - 1) / gridCols
	step := data.ImageSide + 2
	img := image.NewRGBA(image.Rect(0, 0, gridCols*step+2, gridRows*step+2))

	maxAbs := 1e-6
	for k := range nShow {
		for i := range data.ImageSize {
			if av := math.Abs(w.At(i, k)); av > maxAbs {
				maxAbs = av
			}
		}
	}

	for k := range nShow {
		ox := 2 + (k%gridCols)*step
		oy := 2 + (k/gridCols)*step
		for y := range data.ImageSide {
			for x := range data.ImageSide {
				v := w.At(y*data.ImageSide+x, k) / maxAbs
				img.SetRGBA(ox+x, oy+y, divergingColor(v))
			}
		}
	}
	return ui.NewBitmap(img).Pixelated()
}

// divergingColor maps [-1, 0, +1] to [blue, dark, orange].
func divergingColor(v float64) color.RGBA {
	if v < -1 {
		v = -1
	}
	if v > 1 {
		v = 1
	}
	const bgR, bgG, bgB = 29.0, 33.0, 41.0
	if v >= 0 {
		return color.RGBA{
			R: uint8(bgR + v*(255.0-bgR)),
			G: uint8(bgG + v*(179.0-bgG)),
			B: uint8(bgB + v*(71.0-bgB)),
			A: 255,
		}
	}
	t := -v
	return color.RGBA{
		R: uint8(bgR + t*(77.0-bgR)),
		G: uint8(bgG + t*(163.0-bgG)),
		B: uint8(bgB + t*(255.0-bgB)),
		A: 255,
	}
}

func (a *App) resetTrainer() {
	if !a.PhotosLoaded {
		return
	}
	tr := &a.Training
	tNew, err := nn.NewTrainer(tr.hiddenLayers(), tr.Activation, tr.InitScale, 0, a.TrainPhotos, a.TrainDigits)
	if err != nil {
		tr.mu.Lock()
		tr.Status = err.Error()
		tr.mu.Unlock()
		return
	}
	snap := tNew.Snapshot()
	bmp := buildFirstLayerBitmap(tNew.Net.Weights[0])

	tr.mu.Lock()
	tr.Trainer = tNew
	tr.Snapshot = &snap
	tr.FirstLayerBitmap = bmp
	tr.Status = fmt.Sprintf("New network %v (%s, %d params)", tNew.Net.Layers, tNew.Net.Activation, tNew.Net.NumParams())
	tr.mu.Unlock()
}

func (a *App) startTraining() {
	if !a.PhotosLoaded {
		return
	}
	tr := &a.Training
	tr.mu.Lock()
	if tr.Running {
		tr.mu.Unlock()
		return
	}
	if tr.Trainer == nil {
		tNew, err := nn.NewTrainer(tr.hiddenLayers(), tr.Activation, tr.InitScale, 0, a.TrainPhotos, a.TrainDigits)
		if err != nil {
			tr.Status = err.Error()
			tr.mu.Unlock()
			return
		}
		tr.Trainer = tNew
	}
	ctx, cancel := context.WithCancel(context.Background())
	tr.cancel = cancel
	tr.Running = true
	tr.Paused = false
	tr.Status = "Training..."
	totalEpochs := max(1, int(tr.Epochs))
	tr.mu.Unlock()

	go func() {
		defer func() {
			a.updateUI(func() {
				tr.mu.Lock()
				tr.Running = false
				tr.Paused = false
				tr.cancel = nil
				tr.mu.Unlock()
			})
		}()

		for ep := range totalEpochs {
			for {
				if ctx.Err() != nil {
					a.updateUI(func() {
						tr.mu.Lock()
						tr.Status = "Training stopped."
						tr.mu.Unlock()
					})
					return
				}
				tr.mu.RLock()
				paused := tr.Paused
				tr.mu.RUnlock()
				if !paused {
					break
				}
				time.Sleep(50 * time.Millisecond)
			}

			tr.mu.RLock()
			trainer := tr.Trainer
			lr := tr.LR
			if tr.Cosine && totalEpochs > 1 {
				lr = 0.001 + 0.5*(tr.LR-0.001)*(1+math.Cos(math.Pi*float64(ep)/float64(totalEpochs)))
			}
			params := tr.liveParams(lr)
			slow := tr.SlowMotion
			tr.mu.RUnlock()

			m := trainer.RunEpoch(params)
			snap := trainer.Snapshot()
			bmp := buildFirstLayerBitmap(trainer.Net.Weights[0])

			_ = trainer.Net.Save(a.Paths.ModelFile)

			a.updateUI(func() {
				tr.mu.Lock()
				tr.Snapshot = &snap
				tr.FirstLayerBitmap = bmp
				tr.Status = fmt.Sprintf("Epoch %d: val_acc=%.1f%%, val_loss=%.4f", trainer.Epoch(), m.ValAcc*100, m.ValLoss)
				tr.mu.Unlock()
				a.ModelChanged()
			})

			if trainer.Exploded() {
				a.updateUI(func() {
					tr.mu.Lock()
					tr.Status = "Exploded (NaN/Inf): lower the learning rate and create a new network."
					tr.mu.Unlock()
				})
				return
			}
			if slow > 0 {
				time.Sleep(time.Duration(slow * float64(time.Second)))
			}
		}

		a.updateUI(func() {
			tr.mu.Lock()
			tr.Status = "Training complete. Model saved."
			tr.mu.Unlock()
		})
	}()
}

func (a *App) stopTraining() {
	tr := &a.Training
	tr.mu.RLock()
	cancel := tr.cancel
	tr.mu.RUnlock()
	if cancel != nil {
		cancel()
	}
}
