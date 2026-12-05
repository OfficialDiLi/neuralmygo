package ui

import (
	"image"
	"image/color"
	"math"
	"math/rand/v2"
	"sort"
	"strconv"

	"github.com/egoist/mygo/ui"
	"gonum.org/v1/gonum/mat"

	"neuralmygo/internal/data"
	"neuralmygo/internal/nn"
)

const (
	boardSide = 280
	netWidth  = 460
	netHeight = 500
)

// NeuronKey identifies a single neuron by (layer, index).
type NeuronKey struct {
	Layer int
	Index int
}

// DrawingBoard holds the 280x280 stroke canvas, 28x28 preview, and network diagram state.
type DrawingBoard struct {
	CanvasBuf  []uint8
	BoardBmp   *ui.Bitmap
	PreviewBuf []uint8
	PreviewBmp *ui.Bitmap

	Brush      float64
	Noise      float64
	FixedNoise []float64

	wasPressed bool
	lastX      float32
	lastY      float32

	Activations []*mat.Dense
	Selected    *NeuronKey
	Positions   [][]ui.Point // [layer][neuron] in diagram-local coordinates
}

func newDrawingBoard() DrawingBoard {
	rng := rand.New(rand.NewPCG(1, 0))
	fixed := make([]float64, data.ImageSize)
	for i := range fixed {
		fixed[i] = rng.NormFloat64()
	}
	b := DrawingBoard{
		CanvasBuf:  make([]uint8, boardSide*boardSide),
		PreviewBuf: make([]uint8, data.ImageSize),
		Brush:      20,
		Noise:      0,
		FixedNoise: fixed,
	}
	b.BoardBmp = grayscaleBitmap(b.CanvasBuf, boardSide, boardSide)
	b.PreviewBmp = grayscaleBitmap(b.PreviewBuf, data.ImageSide, data.ImageSide)
	return b
}

func (b *DrawingBoard) clear() {
	for i := range b.CanvasBuf {
		b.CanvasBuf[i] = 0
	}
	for i := range b.PreviewBuf {
		b.PreviewBuf[i] = 0
	}
	b.BoardBmp = grayscaleBitmap(b.CanvasBuf, boardSide, boardSide)
	b.PreviewBmp = grayscaleBitmap(b.PreviewBuf, data.ImageSide, data.ImageSide)
	b.Activations = nil
	b.wasPressed = false
}

func (b *DrawingBoard) loadExample(testPhotos [][]uint8) {
	if len(testPhotos) == 0 {
		return
	}
	idx := rand.IntN(len(testPhotos))
	src := testPhotos[idx]
	// Upscale 28x28 -> 280x280 (10x10 blocks) so the user can also draw over it.
	for y := range boardSide {
		sy := y / 10
		for x := range boardSide {
			sx := x / 10
			b.CanvasBuf[y*boardSide+x] = src[sy*data.ImageSide+sx]
		}
	}
	b.BoardBmp = grayscaleBitmap(b.CanvasBuf, boardSide, boardSide)
}

func (b *DrawingBoard) strokeTo(x, y float32) bool {
	if !b.wasPressed {
		b.wasPressed = true
		b.lastX, b.lastY = x, y
		b.paintCircle(float64(x), float64(y))
		return true
	}
	dx := x - b.lastX
	dy := y - b.lastY
	dist := math.Hypot(float64(dx), float64(dy))
	if dist < 1.0 {
		return false
	}
	steps := int(math.Ceil(dist / 2.0))
	for s := 1; s <= steps; s++ {
		t := float64(s) / float64(steps)
		b.paintCircle(float64(b.lastX)+float64(dx)*t, float64(b.lastY)+float64(dy)*t)
	}
	b.lastX, b.lastY = x, y
	return true
}

func (b *DrawingBoard) paintCircle(cx, cy float64) {
	rad := b.Brush / 2.0
	radSq := rad * rad
	x0 := max(0, int(math.Floor(cx-rad)))
	x1 := min(boardSide-1, int(math.Ceil(cx+rad)))
	y0 := max(0, int(math.Floor(cy-rad)))
	y1 := min(boardSide-1, int(math.Ceil(cy+rad)))
	for y := y0; y <= y1; y++ {
		dy := float64(y) - cy
		for x := x0; x <= x1; x++ {
			dx := float64(x) - cx
			d2 := dx*dx + dy*dy
			if d2 <= radSq {
				// Soft anti-aliased brush edge.
				val := 255.0
				if rad > 2 {
					edge := math.Sqrt(d2) / rad
					if edge > 0.7 {
						val = 255.0 * (1.0 - (edge-0.7)/0.3)
					}
				}
				u := uint8(clamp01(val/255.0) * 255.0)
				if u > b.CanvasBuf[y*boardSide+x] {
					b.CanvasBuf[y*boardSide+x] = u
				}
			}
		}
	}
}

func (b *DrawingBoard) evaluate(net *nn.NeuralNetwork, temperature float64) {
	b.BoardBmp = grayscaleBitmap(b.CanvasBuf, boardSide, boardSide)
	prepped, ok := data.PrepareDrawing(b.CanvasBuf, boardSide, boardSide)
	if !ok {
		for i := range b.PreviewBuf {
			b.PreviewBuf[i] = 0
		}
		b.PreviewBmp = grayscaleBitmap(b.PreviewBuf, data.ImageSide, data.ImageSide)
		b.Activations = nil
		return
	}

	xVec := make([]float64, data.ImageSize)
	for i, v := range prepped {
		val := float64(v) / 255.0
		if b.Noise > 0 {
			val = clamp01(val + b.Noise*b.FixedNoise[i])
		}
		xVec[i] = val
		b.PreviewBuf[i] = uint8(math.Round(val * 255.0))
	}
	b.PreviewBmp = grayscaleBitmap(b.PreviewBuf, data.ImageSide, data.ImageSide)

	if net == nil {
		b.Activations = nil
		return
	}
	X := mat.NewDense(1, data.ImageSize, xVec)
	acts := net.Forward(X)

	// Apply temperature scaling to the output layer probabilities if != 1.0.
	if temperature > 0 && math.Abs(temperature-1.0) > 1e-6 && len(acts) >= 2 {
		// Recompute logits of last layer from penultimate activation.
		lastIdx := len(net.Weights) - 1
		prev := acts[lastIdx]
		_, outCols := net.Weights[lastIdx].Dims()
		Z := mat.NewDense(1, outCols, nil)
		Z.Mul(prev, net.Weights[lastIdx])
		logits := make([]float64, outCols)
		for j := range outCols {
			logits[j] = Z.At(0, j) + net.Biases[lastIdx][j]
		}
		_, _, probs := nn.SoftmaxSteps(logits, temperature)
		acts[len(acts)-1] = mat.NewDense(1, outCols, probs)
	}
	b.Activations = acts
}

func (b *DrawingBoard) ensurePositions(layers []int, width, height float32) {
	if len(layers) < 2 {
		b.Positions = nil
		return
	}
	if width <= 0 {
		width = netWidth
	}
	if height <= 0 {
		height = netHeight
	}
	// Skip input 784 in circle layout (shown as 28x28 thumbnail on the left).
	nCols := len(layers)
	pos := make([][]ui.Point, nCols)
	marginX := min(float32(60), width*0.16)
	colStep := (width - 2*marginX) / float32(max(1, nCols-1))

	for l, count := range layers {
		x := marginX + float32(l)*colStep
		if l == 0 {
			// Input layer represented by 16 vertical anchor points along the right edge of the 28x28 thumbnail.
			const anchors = 16
			pos[0] = make([]ui.Point, anchors)
			for i := range anchors {
				y := height/2 - 42 + float32(i)*84.0/float32(anchors-1)
				pos[0][i] = ui.Point{X: x + 42, Y: y}
			}
			continue
		}
		pos[l] = make([]ui.Point, count)
		topPad := float32(24)
		availH := height - 2*topPad
		for i := range count {
			y := height / 2
			if count > 1 {
				y = topPad + float32(i)*availH/float32(count-1)
			}
			pos[l][i] = ui.Point{X: x, Y: y}
		}
	}
	b.Positions = pos
}

func (b *DrawingBoard) drawDiagram(p *ui.Painter, r ui.Rect, net *nn.NeuralNetwork, switchedOff map[NeuronKey]bool) {
	p.Fill(r, ui.RGBA(24, 27, 34, 255), 8)
	if net == nil {
		return
	}
	b.ensurePositions(net.Layers, r.W, r.H)
	if len(b.Positions) < 2 {
		return
	}

	// Draw top-k strongest connections between all layers (including input thumbnail -> layer 1).
	type edge struct {
		x0, y0, x1, y1 float32
		val            float64
	}
	for l := 0; l < len(net.Weights); l++ {
		srcPos := b.Positions[l]
		dstPos := b.Positions[l+1]
		W := net.Weights[l]
		rows, cols := W.Dims()
		edges := make([]edge, 0, len(srcPos)*cols)
		if l == 0 {
			// Aggregate 784 input pixels into len(srcPos) vertical bands along the thumbnail.
			bandSize := max(1, rows/len(srcPos))
			for aIdx := range srcPos {
				startRow := aIdx * bandSize
				endRow := min(rows, startRow+bandSize)
				for j := range cols {
					var sum float64
					for rIdx := startRow; rIdx < endRow; rIdx++ {
						act := 1.0
						if b.Activations != nil && len(b.Activations) > 0 {
							act = b.Activations[0].At(0, rIdx)
						}
						sum += act * W.At(rIdx, j)
					}
					v := sum / float64(max(1, endRow-startRow))
					if math.Abs(v) > 1e-4 {
						edges = append(edges, edge{
							x0:  r.X + srcPos[aIdx].X,
							y0:  r.Y + srcPos[aIdx].Y,
							x1:  r.X + dstPos[j].X,
							y1:  r.Y + dstPos[j].Y,
							val: v,
						})
					}
				}
			}
		} else {
			for i := range rows {
				act := 1.0
				if b.Activations != nil && l < len(b.Activations) {
					act = b.Activations[l].At(0, i)
				}
				for j := range cols {
					v := act * W.At(i, j)
					if math.Abs(v) > 1e-4 {
						edges = append(edges, edge{
							x0:  r.X + srcPos[i].X,
							y0:  r.Y + srcPos[i].Y,
							x1:  r.X + dstPos[j].X,
							y1:  r.Y + dstPos[j].Y,
							val: v,
						})
					}
				}
			}
		}
		sort.Slice(edges, func(a, b int) bool {
			return math.Abs(edges[a].val) > math.Abs(edges[b].val)
		})
		limit := min(len(edges), 180)
		maxV := 1e-4
		if limit > 0 {
			maxV = math.Abs(edges[0].val)
		}
		for k := range limit {
			e := edges[k]
			strength := clamp01(math.Abs(e.val) / maxV)
			alpha := float32(0.15 + strength*0.65)
			col := ui.RGBA(77, 163, 255, alpha)
			if e.val >= 0 {
				col = ui.RGBA(255, 179, 71, alpha)
			}
			p.StrokePolyline([][2]float32{{e.x0, e.y0}, {e.x1, e.y1}}, float32(0.7+strength*1.6), col)
		}
	}

	// Draw input 28x28 thumbnail on layer 0.
	if b.PreviewBmp != nil {
		inPos := b.Positions[0][0]
		thumb := ui.Rect{X: r.X + inPos.X - 84, Y: r.Y + r.H/2 - 42, W: 84, H: 84}
		p.Image(b.PreviewBmp, thumb, ui.Contain)
	}

	// Draw neuron circles for layers 1..N.
	for l := 1; l < len(b.Positions); l++ {
		pts := b.Positions[l]
		rad := float32(6)
		if len(pts) > 40 {
			rad = 3.5
		} else if len(pts) <= 12 {
			rad = 9
		}
		maxAct := 1e-4
		if b.Activations != nil && l < len(b.Activations) {
			for i := range pts {
				if v := math.Abs(b.Activations[l].At(0, i)); v > maxAct {
					maxAct = v
				}
			}
		}
		for i, pt := range pts {
			cx, cy := r.X+pt.X, r.Y+pt.Y
			actNorm := 0.0
			if b.Activations != nil && l < len(b.Activations) {
				actNorm = clamp01(b.Activations[l].At(0, i) / maxAct)
			}
			fill := ui.RGBA(
				uint8(40+actNorm*215),
				uint8(44+actNorm*135),
				uint8(54+actNorm*17),
				255,
			)
			key := NeuronKey{Layer: l - 1, Index: i}
			if switchedOff[key] {
				p.Fill(ui.Rect{X: cx - rad - 2, Y: cy - rad - 2, W: (rad + 2) * 2, H: (rad + 2) * 2}, ui.RGBA(224, 93, 111, 255), rad+2)
			}
			if b.Selected != nil && *b.Selected == key {
				p.Fill(ui.Rect{X: cx - rad - 2, Y: cy - rad - 2, W: (rad + 2) * 2, H: (rad + 2) * 2}, ui.RGBA(255, 255, 255, 255), rad+2)
			}
			p.Fill(ui.Rect{X: cx - rad, Y: cy - rad, W: rad * 2, H: rad * 2}, fill, rad)
			if l == len(b.Positions)-1 {
				p.Text(cx+rad+8, cy-7, strconv.Itoa(i), 12, ui.RGBA(220, 224, 232, 255))
			}
		}
	}
}

func (b *DrawingBoard) hitTestNeuron(lx, ly float32) *NeuronKey {
	bestDist := float32(16.0)
	var hit *NeuronKey
	for l := 1; l < len(b.Positions); l++ {
		for i, pt := range b.Positions[l] {
			d := float32(math.Hypot(float64(lx-pt.X), float64(ly-pt.Y)))
			if d < bestDist {
				bestDist = d
				k := NeuronKey{Layer: l - 1, Index: i}
				hit = &k
			}
		}
	}
	return hit
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

var _ = image.Rect
var _ = color.RGBA{}
