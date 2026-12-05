# neuralmygo

An educational MNIST handwritten digit-recognition neural network built from scratch in **Go**, **Gonum**, and **MyGo**.

- **Author**: Yahaya Minkail
- **GitHub**: [OfficialDiLi](https://github.com/OfficialDiLi)
- **Stack**: Go · Gonum (`gonum.org/v1/gonum`, `gonum.org/v1/plot`) · MyGo (`github.com/egoist/mygo`)

---

## Features

- **From-Scratch MLP Engine (`gonum/mat`)**: Configurable multi-layer perceptron (default `784 → 64 → 32 → 10`) with ReLU, Leaky ReLU, Sigmoid, and Tanh activations, He/LeCun initialization, SGD with momentum, cosine LR schedule, L2 regularization, and inverted dropout.
- **Pure-Go `.npy` / `.npz` Codec & Image Pipeline**: Reads and writes NumPy `.npy`/`.npz` archives without CGo, downloads MNIST with atomic `.partial` → `.npz` swaps, and performs 28×28 bilinear rotation/shift, morphological stroke dilation/erosion, and center-of-mass drawing normalization.
- **GPU-Rendered Native GUI (`mygo/ui` & `mygo/ui/chart`)**:
  1. **1 · Data**: Download MNIST (subset or full 60k/10k), inspect 10×10 sample mosaic, average digits, class distribution, and log-scale pixel intensity histogram.
  2. **2 · Training**: Live-editable hyperparameters, real-time batch/epoch loss & accuracy charts, per-layer gradient norms, first-layer weight tiles, and weight distribution curves.
  3. **3 · Evaluation**: Spoil test photos with Gaussian noise, rotation, and stroke thickness; inspect confusion matrix, SVD 2D point map, and robustness curves.
  4. **4 · Draw & Lab**: 280×280 drawing canvas with 28×28 normalized preview, interactive neural network diagram with clickable neurons, live prediction probabilities, and perturbation lab (temperature, weight noise, pruning, per-neuron overrides).
  5. **5 · Inside the Network**: Layer-by-layer weight matrix heatmap aligned with bias, weighted sum `z`, activation `a`, and step-by-step softmax math.
  6. **6 · Info**: Architecture summary, CLI reference, and project metadata.
- **Interactive Assistant (`F2`) & Pick Mode (`F1`)**: Context-aware diagnostics, searchable concept glossary, and click-to-explain controls.
- **Headless CLI**: Run dataset download, exploration, training, evaluation, and reset from the terminal with PNG chart output.

---

## Quick Start

### Prerequisites

- Go 1.27+ (matching `neuralmygo/go.mod`)

### Run the GUI

```bash
cd neuralmygo
go run .
```

### Run Tests & Vet

```bash
cd neuralmygo
go test ./...
go vet ./...
```

### Build Native Desktop Bundle

```bash
cd neuralmygo
go tool mygo build
```

Artifacts are written to `neuralmygo/build/`.

---

## CLI Usage

Passing any subcommand runs headlessly without opening the GUI:

```bash
# Download MNIST (default: 100 train / 20 test per digit; use --all for 60k/10k)
go run . download --per-digit 100 --test-per-digit 20

# Print dataset statistics and generate data/charts/exploration.png
go run . explore

# Train a network and save model.npz + training curves
go run . train --epochs 60 --lr 0.05 --hidden 64,32 --activation relu

# Evaluate saved model under noise/rotation/thickness perturbations
go run . evaluate --noise 0.2 --rotation 15 --thickness 0

# Delete saved model and charts (add --all to also remove downloaded photos)
go run . reset --yes
```

---

## Project Structure

```text
neuralmygo/
├── main.go                 # CLI dispatcher & MyGo window entry point
├── mygo.json               # MyGo app bundle configuration
├── resources/              # Application icon assets
└── internal/
    ├── project/            # App metadata & portable/user data directory detection
    ├── npz/                # Pure-Go .npy v1.0 / .npz reader and writer
    ├── storage/            # Data paths, settings.json, and project reset
    ├── data/               # MNIST downloader, PNG/NPZ collection storage, 28×28 transforms
    ├── nn/                 # MLP, activations, trainer, robustness sweep, SVD 2D PCA
    ├── assistant/          # Diagnostic rules, knowledge base, and keyword search
    ├── cli/                # Headless subcommands and gonum/plot PNG charts
    └── ui/                 # MyGo immediate-mode tabs, drawing board, lab, and headless UI tests
```
