package ui

import (
	"context"
	"fmt"
	"math"
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/chart"

	"neuralmygo/internal/data"
)

// DataState holds state for Tab 1 (Data).
type DataState struct {
	PerDigit     float64
	TestPerDigit float64

	Downloading bool
	Progress    float64
	Status      string

	ResetOpen bool

	SampleMosaic *ui.Bitmap
	AvgMosaic    *ui.Bitmap
	TrainCounts  [10]int
	TestCounts   [10]int
	HistBins     [32]int
	BlackPct     float64
	MeanPixel    float64
}

func (d *DataState) clearVisuals() {
	d.SampleMosaic = nil
	d.AvgMosaic = nil
	d.TrainCounts = [10]int{}
	d.TestCounts = [10]int{}
	d.HistBins = [32]int{}
	d.BlackPct = 0
	d.MeanPixel = 0
}

func (d *DataState) recompute(trainPhotos [][]uint8, trainDigits, testDigits []int) {
	d.clearVisuals()
	if len(trainPhotos) == 0 {
		return
	}

	for _, dig := range trainDigits {
		if dig >= 0 && dig < 10 {
			d.TrainCounts[dig]++
		}
	}
	for _, dig := range testDigits {
		if dig >= 0 && dig < 10 {
			d.TestCounts[dig]++
		}
	}

	// Pixel statistics + 32-bin histogram (0..255).
	var zeros, sum, total int64
	for _, p := range trainPhotos {
		for _, v := range p {
			total++
			if v == 0 {
				zeros++
			}
			sum += int64(v)
			bin := int(v) / 8
			if bin > 31 {
				bin = 31
			}
			d.HistBins[bin]++
		}
	}
	if total > 0 {
		d.BlackPct = float64(zeros) / float64(total) * 100
		d.MeanPixel = float64(sum) / float64(total)
	}

	// 10x10 sample mosaic (up to 10 examples per digit).
	samples := make([][]uint8, 0, 100)
	for digit := range 10 {
		count := 0
		for i, dig := range trainDigits {
			if dig == digit {
				samples = append(samples, trainPhotos[i])
				count++
				if count == 10 {
					break
				}
			}
		}
		for count < 10 {
			samples = append(samples, make([]uint8, data.ImageSize))
			count++
		}
	}
	if buf, w, h := buildMosaic(samples, 10, 1); len(buf) > 0 {
		d.SampleMosaic = grayscaleBitmap(buf, w, h)
	}

	// 10 average digits in a 5x2 grid.
	avgImgs := make([][]uint8, 10)
	for digit := range 10 {
		acc := make([]float64, data.ImageSize)
		var cnt float64
		for i, dig := range trainDigits {
			if dig == digit {
				cnt++
				for j, v := range trainPhotos[i] {
					acc[j] += float64(v)
				}
			}
		}
		img := make([]uint8, data.ImageSize)
		if cnt > 0 {
			for j := range acc {
				img[j] = uint8(math.Round(acc[j] / cnt))
			}
		}
		avgImgs[digit] = img
	}
	if buf, w, h := buildMosaic(avgImgs, 5, 2); len(buf) > 0 {
		d.AvgMosaic = magmaBitmap(buf, w, h)
	}
}

func (a *App) viewDataTab(c *ui.Context) {
	t := c.Theme()
	ui.Row(c).Fill().Gap(20).Children(func() {
		// Left control column
		ui.Scroll(c).Width(320).FillHeight().Children(func() {
			ui.Column(c).FillWidth().Gap(10).PaddingBottom(16).Children(func() {
			ui.Text(c, "The dataset").FontSize(18).Bold()
			ui.Text(c, "28x28 grayscale photos of handwritten digits (MNIST). Exploring the data before training helps understand what the network learns.").
				FontSize(13).TextColor(t.TextMuted)

			sectionTitle(c, "Photos to save per digit")
			ui.Row(c).Gap(10).Children(func() {
				ui.Column(c).Grow(1).Gap(4).Children(func() {
					ui.Text(c, "Training").FontSize(12).TextColor(t.TextMuted)
					ui.NumberInput(c, &a.Data.PerDigit, 10, 1000, 10)
				})
				ui.Column(c).Grow(1).Gap(4).Children(func() {
					ui.Text(c, "Test").FontSize(12).TextColor(t.TextMuted)
					ui.NumberInput(c, &a.Data.TestPerDigit, 5, 500, 5)
				})
			})

			dlBtn := ui.PrimaryButton(c, "Download the photos").FillWidth()
			if a.Data.Downloading {
				dlBtn = dlBtn.Disabled(true)
			}
			if dlBtn.Clicked() {
				a.startDownload(false)
			}

			allBtn := ui.Button(c, "Download the whole collection (60k/10k)").FillWidth()
			if a.Data.Downloading {
				allBtn = allBtn.Disabled(true)
			}
			if allBtn.Clicked() {
				a.startDownload(true)
			}

			if a.Data.Downloading {
				ui.Progress(c, a.Data.Progress).FillWidth()
			}
			if a.Data.Status != "" {
				ui.Text(c, a.Data.Status).FontSize(12).TextColor(t.TextMuted)
			}

			sectionTitle(c, "Start from scratch")
			ui.Text(c, "Deletes the trained model and saved charts (and optionally photos). Settings are kept.").
				FontSize(12).TextColor(t.TextMuted)
			if ui.Button(c, "Reset project...").FillWidth().Clicked() {
				a.Data.ResetOpen = true
			}
			})
		})

		// Right exploration area
		ui.Scroll(c).Grow(1).FillHeight().Children(func() {
			if !a.PhotosLoaded {
				ui.Column(c).Fill().Center().Gap(8).Padding(32).Children(func() {
					ui.Text(c, "No photos downloaded yet").FontSize(18).Bold()
					msg := "Click \"Download the photos\" on the left to fetch MNIST (~11 MB)."
					if a.PhotosErr != "" {
						msg = a.PhotosErr
					}
					ui.Text(c, msg).FontSize(13).TextColor(t.TextMuted)
				})
				return
			}

			ui.Column(c).FillWidth().Gap(16).PaddingBottom(20).Children(func() {
				// 4 metric tiles
				ui.Row(c).FillWidth().Gap(12).Wrap().Children(func() {
					metricTile(c, "Training photos", fmt.Sprintf("%d", len(a.TrainPhotos)))
					metricTile(c, "Test photos", fmt.Sprintf("%d", len(a.TestPhotos)))
					metricTile(c, "Black pixels (0)", fmt.Sprintf("%.1f%%", a.Data.BlackPct))
					metricTile(c, "Avg pixel value", fmt.Sprintf("%.1f", a.Data.MeanPixel))
				})

				// Bitmaps row: sample mosaic + average digits
				ui.Row(c).FillWidth().Gap(16).Wrap().AlignItems(ui.Start).Children(func() {
					if a.Data.SampleMosaic != nil {
						ui.Column(c).Gap(6).Children(func() {
							ui.Text(c, "10 sample photos per digit (0–9)").FontSize(13).Bold()
							ui.Image(c, a.Data.SampleMosaic).Width(320).Height(320).Border(1, t.Border).Radius(4)
						})
					}
					if a.Data.AvgMosaic != nil {
						ui.Column(c).Gap(6).Children(func() {
							ui.Text(c, "Average digit per class").FontSize(13).Bold()
							ui.Image(c, a.Data.AvgMosaic).Width(260).Height(110).Border(1, t.Border).Radius(4)
						})
					}
				})

				// Bar chart: photos per digit
				ui.Column(c).FillWidth().Gap(6).Children(func() {
					ui.Text(c, "Photos per digit (train)").FontSize(13).Bold()
					labels := make([]string, 10)
					maxCnt := 1.0
					for i := range 10 {
						labels[i] = strconv.Itoa(i)
						if float64(a.Data.TrainCounts[i]) > maxCnt {
							maxCnt = float64(a.Data.TrainCounts[i])
						}
					}
					x := chart.NewBand(labels...).Padding(0.25, 0.1)
					y := chart.NewLinear(0, maxCnt*1.1).Nice(4)
					chart.Plot(c, chart.Axes{Left: y.Ticks(4), Bottom: x.Ticks()}, func(area ui.Element) {
						for i := range 10 {
							v := float64(a.Data.TrainCounts[i])
							chart.Rect(c, x.Band(i), y.Span(0, v)).
								Background(t.Accent).
								Radius(3).
								Tooltip(fmt.Sprintf("Digit %d: %d train, %d test", i, a.Data.TrainCounts[i], a.Data.TestCounts[i]))
						}
					}).Height(180).Gap(8).FillWidth()
				})

				// Pixel intensity histogram (log scale)
				ui.Column(c).FillWidth().Gap(6).Children(func() {
					ui.Text(c, "Pixel values (log scale): most pixels are black (0), strokes near 255").FontSize(13).Bold()
					binLabels := make([]string, 32)
					maxBin := 10.0
					for i := range 32 {
						if i%4 == 0 {
							binLabels[i] = strconv.Itoa(i * 8)
						}
						if float64(a.Data.HistBins[i]) > maxBin {
							maxBin = float64(a.Data.HistBins[i])
						}
					}
					x := chart.NewBand(binLabels...).Padding(0.15, 0.05)
					y := chart.NewLog(1, maxBin*1.2)
					chart.Plot(c, chart.Axes{Left: y.Ticks(4), Bottom: x.Ticks()}, func(area ui.Element) {
						for i := range 32 {
							cnt := max(1, a.Data.HistBins[i])
							chart.Rect(c, x.Band(i), y.Span(1, float64(cnt))).
								Background(t.Accent).
								Tooltip(fmt.Sprintf("Pixels %d–%d: %d", i*8, i*8+7, a.Data.HistBins[i]))
						}
					}).Height(160).Gap(8).FillWidth()
				})
			})
		})
	})

	if a.Data.ResetOpen {
		choice := ui.AlertDialog(c, &a.Data.ResetOpen, "Reset project?",
			"Delete the trained model and saved charts? You can also delete the downloaded photos.",
			"Keep photos", "Delete photos too", "Cancel")
		switch choice {
		case 0:
			if err := a.Paths.Reset(false); err != nil {
				a.Data.Status = err.Error()
			} else {
				a.Data.Status = "Model and charts deleted."
			}
		case 1:
			if err := a.Paths.Reset(true); err != nil {
				a.Data.Status = err.Error()
			} else {
				a.Data.Status = "All data (including photos) deleted."
				a.PhotosChanged()
			}
		}
	}
}

func (a *App) startDownload(all bool) {
	if a.Data.Downloading {
		return
	}
	a.Data.Downloading = true
	a.Data.Progress = 0
	a.Data.Status = "Downloading MNIST..."

	perDigit := int(a.Data.PerDigit)
	testPerDigit := int(a.Data.TestPerDigit)
	if all {
		perDigit, testPerDigit = 0, 0
	}

	go func() {
		ds, err := data.DownloadMNIST(context.Background(), a.Paths, func(frac float64) {
			a.updateUI(func() {
				a.Data.Progress = frac * 0.4
				a.Data.Status = fmt.Sprintf("Downloading MNIST: %.0f%%", frac*100)
			})
		})
		if err != nil {
			a.updateUI(func() {
				a.Data.Downloading = false
				a.Data.Status = fmt.Sprintf("Download failed: %v", err)
			})
			return
		}

		trN, teN, err := data.SaveCollection(a.Paths, ds, perDigit, testPerDigit, func(frac float64) {
			a.updateUI(func() {
				a.Data.Progress = 0.4 + frac*0.6
				a.Data.Status = fmt.Sprintf("Saving photos: %.0f%%", frac*100)
			})
		})
		a.updateUI(func() {
			a.Data.Downloading = false
			if err != nil {
				a.Data.Status = fmt.Sprintf("Save failed: %v", err)
				return
			}
			a.Data.Progress = 1.0
			a.Data.Status = fmt.Sprintf("Saved %d train and %d test photos.", trN, teN)
			a.PhotosChanged()
		})
	}()
}
