package ui

import (
	"fmt"
	"os"

	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/nn"
)

// DrawState holds state for Tab 4 (Draw & Lab).
type DrawState struct {
	Board      DrawingBoard
	Lab        LabState
	NeedsModel bool
	ModelErr   string
}

func newDrawState() DrawState {
	return DrawState{
		Board:      newDrawingBoard(),
		Lab:        newLabState(),
		NeedsModel: true,
	}
}

func (a *App) ensureDrawModel() {
	if !a.Draw.NeedsModel {
		return
	}
	a.Draw.NeedsModel = false
	if _, err := os.Stat(a.Paths.ModelFile); os.IsNotExist(err) {
		a.Draw.Lab.setOriginal(nil)
		a.Draw.ModelErr = "No trained model found. Train a network in Tab 2 first."
		return
	}
	net, err := nn.Load(a.Paths.ModelFile)
	if err != nil {
		a.Draw.ModelErr = err.Error()
		return
	}
	a.Draw.ModelErr = ""
	a.Draw.Lab.setOriginal(net)
	a.Draw.Board.evaluate(a.Draw.Lab.Modified, a.Draw.Lab.Temperature)
	a.Draw.Lab.evaluateAsync(a.TestPhotos, a.TestDigits, func() {
		a.updateUI(nil)
	})
}

func (a *App) viewDrawTab(c *ui.Context) {
	t := c.Theme()
	a.ensureDrawModel()
	b := &a.Draw.Board
	lab := &a.Draw.Lab

	if a.Draw.ModelErr != "" && lab.Original == nil {
		ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
			ui.Text(c, "No model loaded").FontSize(18).Bold()
			ui.Text(c, a.Draw.ModelErr).FontSize(13).TextColor(t.TextMuted)
		})
		return
	}

	recomputeLab := func() {
		lab.applyChanges()
		b.evaluate(lab.Modified, lab.Temperature)
		lab.evaluateAsync(a.TestPhotos, a.TestDigits, func() {
			a.updateUI(nil)
		})
	}

	drawBoardCol := func(scrollable bool) {
		body := func() {
			ui.Column(c).FillWidth().Gap(8).PaddingBottom(16).Children(func() {
				ui.Text(c, "Draw a digit").FontSize(16).Bold()

				canvasEl := ui.Box(c).
					Width(boardSide).
					Height(boardSide).
					Border(1, t.Border).
					Radius(4).
					Draw(func(p *ui.Painter, r ui.Rect) {
						p.Fill(r, ui.RGBA(0, 0, 0, 255), 4)
						if b.BoardBmp != nil {
							p.Image(b.BoardBmp, r, ui.Contain)
						}
					})

				if canvasEl.RightClicked() || canvasEl.Shortcut(0, ui.KeyDelete) || canvasEl.Shortcut(0, ui.KeyEscape) {
					b.clear()
				}
				if canvasEl.Pressed() {
					if px, py, ok := canvasEl.PointerPosition(); ok {
						if b.strokeTo(px, py) {
							b.evaluate(lab.Modified, lab.Temperature)
						}
					}
				} else {
					b.wasPressed = false
				}

				ui.Row(c).FillWidth().Gap(8).Children(func() {
					if ui.Button(c, "Clear").Grow(1).Clicked() {
						b.clear()
					}
					exBtn := ui.Button(c, "Test photo (E)").Grow(1)
					if !a.PhotosLoaded {
						exBtn = exBtn.Disabled(true)
					}
					if exBtn.Clicked() {
						b.loadExample(a.TestPhotos)
						b.evaluate(lab.Modified, lab.Temperature)
					}
				})

				ui.Textf(c, "Brush thickness: %.0f px", b.Brush).FontSize(12)
				ui.Slider(c, &b.Brush, 6, 40).FillWidth()

				ui.Textf(c, "Noise on drawing: σ = %.2f", b.Noise).FontSize(12)
				if ui.Slider(c, &b.Noise, 0, 0.6).FillWidth().Changed() {
					b.evaluate(lab.Modified, lab.Temperature)
				}

				ui.Text(c, "What the network receives (28×28)").FontSize(12).Bold().PaddingTop(4)
				if b.PreviewBmp != nil {
					ui.Image(c, b.PreviewBmp).Width(84).Height(84).Border(1, t.Border).Radius(4)
				}
			})
		}
		if scrollable {
			ui.Scroll(c).Width(boardSide+8).FillHeight().Children(body)
		} else {
			ui.Column(c).Width(boardSide + 8).Children(body)
		}
	}

	drawDiagramCol := func() {
		ui.Column(c).Grow(1).MinWidth(280).Gap(8).Children(func() {
			ui.Text(c, "The neural network at work").FontSize(16).Bold()
			switchedOff := lab.switchedOffMap()
			diagEl := ui.Box(c).
				FillWidth().
				Height(netHeight).
				Radius(8).
				Draw(func(p *ui.Painter, r ui.Rect) {
					b.drawDiagram(p, r, lab.Modified, switchedOff)
				})
			if diagEl.Clicked() {
				if px, py, ok := diagEl.PointerPosition(); ok {
					if hit := b.hitTestNeuron(px, py); hit != nil {
						b.Selected = hit
					}
				}
			}
			ui.Text(c, "Click any neuron to inspect and modify it in the Lab.").FontSize(11).TextColor(t.TextMuted)
		})
	}

	drawAnswerCol := func() {
		ui.Column(c).Width(165).Gap(8).Children(func() {
			ui.Text(c, "Answer").FontSize(16).Bold()
			ansText := "?"
			confText := "Draw a digit"
			probs := make([]float64, 10)
			if b.Activations != nil && len(b.Activations) > 0 {
				last := b.Activations[len(b.Activations)-1]
				best := 0
				bestP := last.At(0, 0)
				for d := range 10 {
					probs[d] = last.At(0, d)
					if probs[d] > bestP {
						bestP = probs[d]
						best = d
					}
				}
				ansText = fmt.Sprintf("%d", best)
				confText = fmt.Sprintf("%.1f%% confident", bestP*100)
			}
			ui.Text(c, ansText).FontSize(52).Bold().TextColor(t.Accent)
			ui.Text(c, confText).FontSize(12).TextColor(t.TextMuted)

			for d := range 10 {
				prob := probs[d]
				ui.Row(c).FillWidth().Gap(6).AlignItems(ui.Center).Children(func() {
					ui.Textf(c, "%d", d).FontSize(12).Width(14)
					ui.Progress(c, prob).Grow(1)
					ui.Textf(c, "%3.0f%%", prob*100).FontSize(11).Width(34).TextColor(t.TextMuted)
				})
			}
		})
	}

	drawLabCol := func(scrollable bool) {
		body := func() {
			ui.Column(c).FillWidth().Gap(10).PaddingBottom(16).Children(func() {
				ui.Text(c, "Network Lab").FontSize(16).Bold()

				a.pickable(c, "temperature", func() {
					ui.Textf(c, "Temperature: %.2f", lab.Temperature).FontSize(12)
					if ui.Slider(c, &lab.Temperature, 0.1, 4.0).FillWidth().Changed() {
						recomputeLab()
					}
				})

				ui.Textf(c, "Weight noise: %.0f%% of σ", lab.WeightNoise*100).FontSize(12)
				if ui.Slider(c, &lab.WeightNoise, 0.0, 1.0).FillWidth().Changed() {
					recomputeLab()
				}

				a.pickable(c, "pruning", func() {
					ui.Textf(c, "Pruning: %.0f%% zeroed", lab.Pruning*100).FontSize(12)
					if ui.Slider(c, &lab.Pruning, 0.0, 0.99).FillWidth().Changed() {
						recomputeLab()
					}
				})

				lab.mu.RLock()
				hasEval := lab.HasEval
				oAcc, mAcc := lab.OrigAcc, lab.ModAcc
				oLoss, mLoss := lab.OrigLoss, lab.ModLoss
				lab.mu.RUnlock()

				if hasEval {
					sectionTitle(c, "Test set: original → modified")
					ui.Row(c).FillWidth().Gap(8).Wrap().Children(func() {
						metricTile(c, "Accuracy", fmt.Sprintf("%.1f%% → %.1f%%", oAcc*100, mAcc*100))
						metricTile(c, "Loss", fmt.Sprintf("%.3f → %.3f", oLoss, mLoss))
					})
				}

				if b.Selected != nil {
					key := *b.Selected
					ch, exists := lab.Changes[key]
					if !exists {
						ch = NeuronChange{Scale: 1.0}
					}
					sectionTitle(c, fmt.Sprintf("Selected: Layer %d, Neuron %d", key.Layer+1, key.Index))
					if ui.Checkbox(c, &ch.Off, "Switch off neuron").Changed() {
						lab.Changes[key] = ch
						recomputeLab()
					}
					ui.Textf(c, "Bias offset: %+.2f", ch.BiasOffset).FontSize(12)
					if ui.Slider(c, &ch.BiasOffset, -5.0, 5.0).FillWidth().Changed() {
						lab.Changes[key] = ch
						recomputeLab()
					}
					ui.Textf(c, "Weight scale: %.2f×", ch.Scale).FontSize(12)
					if ui.Slider(c, &ch.Scale, 0.0, 3.0).FillWidth().Changed() {
						lab.Changes[key] = ch
						recomputeLab()
					}
				}

				ui.Row(c).Gap(8).FillWidth().PaddingTop(8).Children(func() {
					if ui.Button(c, "Reset lab").Grow(1).Clicked() {
						lab.setOriginal(lab.Original)
						b.evaluate(lab.Modified, lab.Temperature)
						lab.evaluateAsync(a.TestPhotos, a.TestDigits, func() { a.updateUI(nil) })
					}
					if ui.PrimaryButton(c, "Save as model").Grow(1).Disabled(lab.Modified == nil).Clicked() {
						if err := lab.Modified.Save(a.Paths.ModelFile); err != nil {
							lab.Status = err.Error()
						} else {
							lab.Status = "Modified network saved as model."
							a.ModelChanged()
						}
					}
				})
				if lab.Status != "" {
					ui.Text(c, lab.Status).FontSize(12).TextColor(t.TextMuted)
				}
			})
		}
		if scrollable {
			ui.Scroll(c).Width(290).FillHeight().Children(body)
		} else {
			ui.Column(c).Grow(1).MinWidth(260).Children(body)
		}
	}

	if a.contentWidth(c) >= 1060 {
		ui.Row(c).Fill().Gap(16).Children(func() {
			drawBoardCol(true)
			drawDiagramCol()
			drawAnswerCol()
			drawLabCol(true)
		})
	} else {
		ui.Scroll(c).Fill().Children(func() {
			ui.Column(c).FillWidth().Gap(20).PaddingBottom(24).Children(func() {
				ui.Row(c).FillWidth().Gap(16).Wrap().AlignItems(ui.Start).Children(func() {
					drawBoardCol(false)
					drawDiagramCol()
				})
				ui.Row(c).FillWidth().Gap(16).Wrap().AlignItems(ui.Start).Children(func() {
					drawAnswerCol()
					drawLabCol(false)
				})
			})
		})
	}
}
