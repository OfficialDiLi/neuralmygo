package ui

import (
	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/markdown"
)

const infoMarkdown = `# neuralmygo

An educational MNIST digit-recognition neural network rewritten in **Go**, **Gonum**, and **MyGo**.

- **Author**: Yahaya Minkail
- **GitHub**: [OfficialDiLi](https://github.com/OfficialDiLi)
- **Stack**: Go, Gonum, MyGo

## Architecture
- **Core ML (` + "`gonum/mat`" + `)**: Multi-layer perceptron (` + "`784 → 64 → 32 → 10`" + `) with ReLU, Leaky ReLU, Sigmoid, Tanh, He/LeCun initialization, SGD with momentum, L2 regularization, and inverted dropout.
- **Data & Image Pipeline**: Pure-Go ` + "`.npy`/`.npz`" + ` codec, MNIST downloader, atomic PNG/NPZ collection storage, and 28×28 bilinear rotation, shift, morphological stroke thickness, and center-of-mass drawing normalization.
- **GPU-Rendered UI (` + "`mygo/ui` & `mygo/ui/chart`" + `)**: 6 interactive tabs for data exploration, live training charts, test evaluation (confusion matrix + SVD 2D point map + robustness), digit drawing + perturbation lab, and layer-by-layer softmax inspection.

## CLI Subcommands
Run from a terminal without opening the GUI:
` + "```" + `
neuralmygo download --per-digit 100 --test-per-digit 20
neuralmygo explore
neuralmygo train --epochs 60 --lr 0.05
neuralmygo evaluate --noise 0.2 --rotation 15
neuralmygo reset --yes
` + "```" + `
`

func (a *App) viewInfoTab(c *ui.Context) {
	t := c.Theme()
	ui.Scroll(c).Fill().Children(func() {
		ui.Column(c).FillWidth().Gap(16).PaddingBottom(24).Children(func() {
			ui.Row(c).FillWidth().Gap(12).Wrap().AlignItems(ui.Center).Children(func() {
				metricTile(c, "Author", "Yahaya Minkail")
				metricTile(c, "GitHub", "OfficialDiLi")
				metricTile(c, "Stack", "Go, Gonum, MyGo")
			})
			ui.Column(c).
				FillWidth().
				Padding(20).
				Background(t.Surface).
				Border(1, t.Border).
				Radius(8).
				Children(func() {
					markdown.View(c, infoMarkdown, nil)
				})
		})
	})
}
