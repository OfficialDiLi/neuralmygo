package ui

import (
	"image"
	"image/color"

	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/data"
)

func sectionTitle(c *ui.Context, text string) {
	t := c.Theme()
	ui.Text(c, text).FontSize(13).Bold().TextColor(t.TextMuted).PaddingTop(8)
}

func metricTile(c *ui.Context, label, value string) {
	t := c.Theme()
	ui.Column(c).
		Padding(10).
		Gap(4).
		Background(t.Surface).
		Border(1, t.Border).
		Radius(8).
		MinWidth(130).
		Children(func() {
			ui.Text(c, label).FontSize(11).TextColor(t.TextMuted)
			ui.Text(c, value).FontSize(18).Bold()
		})
}

func grayscaleBitmap(pixels []uint8, w, h int) *ui.Bitmap {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			v := pixels[y*w+x]
			img.SetRGBA(x, y, color.RGBA{R: v, G: v, B: v, A: 255})
		}
	}
	return ui.NewBitmap(img).Pixelated()
}

func magmaColor(t float64) color.RGBA {
	if t < 0 {
		t = 0
	}
	if t > 1 {
		t = 1
	}
	// Compact 4-stop magma-like ramp: black -> purple -> orange -> pale yellow.
	type stop struct {
		t       float64
		r, g, b float64
	}
	stops := []stop{
		{0.0, 8, 8, 18},
		{0.35, 114, 31, 129},
		{0.70, 241, 96, 93},
		{1.0, 252, 253, 191},
	}
	for i := 0; i < len(stops)-1; i++ {
		a, b := stops[i], stops[i+1]
		if t >= a.t && t <= b.t {
			f := (t - a.t) / (b.t - a.t)
			return color.RGBA{
				R: uint8(a.r + f*(b.r-a.r)),
				G: uint8(a.g + f*(b.g-a.g)),
				B: uint8(a.b + f*(b.b-a.b)),
				A: 255,
			}
		}
	}
	return color.RGBA{R: 252, G: 253, B: 191, A: 255}
}

func magmaBitmap(pixels []uint8, w, h int) *ui.Bitmap {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, magmaColor(float64(pixels[y*w+x])/255.0))
		}
	}
	return ui.NewBitmap(img).Pixelated()
}

func buildMosaic(images [][]uint8, cols, border int) ([]uint8, int, int) {
	if len(images) == 0 {
		return nil, 0, 0
	}
	rows := (len(images) + cols - 1) / cols
	step := data.ImageSide + border
	w := cols*step + border
	h := rows*step + border
	buf := make([]uint8, w*h)
	for k, img := range images {
		if len(img) < data.ImageSize {
			continue
		}
		ox := border + (k%cols)*step
		oy := border + (k/cols)*step
		for y := range data.ImageSide {
			copy(buf[(oy+y)*w+ox:(oy+y)*w+ox+data.ImageSide], img[y*data.ImageSide:(y+1)*data.ImageSide])
		}
	}
	return buf, w, h
}
