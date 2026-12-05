package cli

import (
	"fmt"
	"image/color"
	"os"
	"path/filepath"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"

	"neuralmygo/internal/nn"
	"neuralmygo/internal/storage"
)

func saveExplorationChart(paths storage.Paths, trainDigits, testDigits []int) (string, error) {
	if err := os.MkdirAll(paths.ChartsDir, 0o755); err != nil {
		return "", err
	}
	trainCounts := make(plotter.Values, 10)
	testCounts := make(plotter.Values, 10)
	for _, d := range trainDigits {
		if d >= 0 && d < 10 {
			trainCounts[d]++
		}
	}
	for _, d := range testDigits {
		if d >= 0 && d < 10 {
			testCounts[d]++
		}
	}

	p := plot.New()
	p.Title.Text = "Dataset: Photos per Digit"
	p.X.Label.Text = "Digit"
	p.Y.Label.Text = "Count"

	w := vg.Points(16)
	bTrain, err := plotter.NewBarChart(trainCounts, w)
	if err != nil {
		return "", err
	}
	bTrain.Color = color.RGBA{R: 77, G: 163, B: 255, A: 255}
	bTrain.Offset = -w / 2

	bTest, err := plotter.NewBarChart(testCounts, w)
	if err != nil {
		return "", err
	}
	bTest.Color = color.RGBA{R: 255, G: 179, B: 71, A: 255}
	bTest.Offset = w / 2

	p.Add(bTrain, bTest)
	p.Legend.Add("train", bTrain)
	p.Legend.Add("test", bTest)
	p.NominalX("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")

	out := filepath.Join(paths.ChartsDir, "exploration.png")
	if err := p.Save(7*vg.Inch, 4*vg.Inch, out); err != nil {
		return "", err
	}
	return out, nil
}

func saveTrainingChart(paths storage.Paths, h nn.History) (string, error) {
	if err := os.MkdirAll(paths.ChartsDir, 0o755); err != nil {
		return "", err
	}
	p := plot.New()
	p.Title.Text = "Training & Validation Accuracy"
	p.X.Label.Text = "Epoch"
	p.Y.Label.Text = "Accuracy (%)"
	p.Y.Min = 0
	p.Y.Max = 100

	n := len(h.ValAcc)
	trainPts := make(plotter.XYs, n)
	valPts := make(plotter.XYs, n)
	for i := range n {
		trainPts[i] = plotter.XY{X: float64(i + 1), Y: h.TrainAcc[i] * 100}
		valPts[i] = plotter.XY{X: float64(i + 1), Y: h.ValAcc[i] * 100}
	}

	lTrain, err := plotter.NewLine(trainPts)
	if err != nil {
		return "", err
	}
	lTrain.Color = color.RGBA{R: 77, G: 163, B: 255, A: 255}
	lTrain.Width = vg.Points(1.8)

	lVal, err := plotter.NewLine(valPts)
	if err != nil {
		return "", err
	}
	lVal.Color = color.RGBA{R: 255, G: 179, B: 71, A: 255}
	lVal.Width = vg.Points(2.0)

	p.Add(lTrain, lVal)
	p.Legend.Add("train acc", lTrain)
	p.Legend.Add("val acc", lVal)

	out := filepath.Join(paths.ChartsDir, "training.png")
	if err := p.Save(7*vg.Inch, 4*vg.Inch, out); err != nil {
		return "", err
	}
	return out, nil
}

func saveEvaluationChart(paths storage.Paths, noiseCurve, rotCurve nn.RobustnessCurve) (string, error) {
	if err := os.MkdirAll(paths.ChartsDir, 0o755); err != nil {
		return "", err
	}
	p := plot.New()
	p.Title.Text = "Robustness vs. Gaussian Noise"
	p.X.Label.Text = "Noise sigma"
	p.Y.Label.Text = "Accuracy (%)"
	p.Y.Min = 0
	p.Y.Max = 100

	pts := make(plotter.XYs, len(noiseCurve.Values))
	for i, s := range noiseCurve.Values {
		pts[i] = plotter.XY{X: s, Y: noiseCurve.Accuracies[i] * 100}
	}
	line, err := plotter.NewLine(pts)
	if err != nil {
		return "", err
	}
	line.Color = color.RGBA{R: 77, G: 163, B: 255, A: 255}
	line.Width = vg.Points(2)
	p.Add(line)

	_ = rotCurve // rotation curve also available for GUI & future multi-panel export
	out := filepath.Join(paths.ChartsDir, "evaluation.png")
	if err := p.Save(7*vg.Inch, 4*vg.Inch, out); err != nil {
		return "", fmt.Errorf("save evaluation chart: %w", err)
	}
	return out, nil
}
