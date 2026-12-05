package data

import (
	"math"
	"math/rand/v2"

	"gonum.org/v1/gonum/mat"
)

// Normalize converts [N][784] uint8 (0..255) into an [N, 784] float64 matrix in [0, 1].
func Normalize(photos [][]uint8) *mat.Dense {
	n := len(photos)
	raw := make([]float64, n*ImageSize)
	for i, p := range photos {
		off := i * ImageSize
		for j, v := range p {
			raw[off+j] = float64(v) / 255.0
		}
	}
	return mat.NewDense(n, ImageSize, raw)
}

// OneHot converts digit labels (0..9) into an [N, 10] float64 matrix.
func OneHot(digits []int) *mat.Dense {
	n := len(digits)
	raw := make([]float64, n*10)
	for i, d := range digits {
		if d >= 0 && d < 10 {
			raw[i*10+d] = 1.0
		}
	}
	return mat.NewDense(n, 10, raw)
}

// RotateShift28 rotates a 28x28 image around (13.5, 13.5) by angleDeg (counter-clockwise)
// and translates by (dx, dy) pixels using bilinear interpolation.
func RotateShift28(img []uint8, angleDeg, dx, dy float64) []uint8 {
	if angleDeg == 0 && dx == 0 && dy == 0 {
		out := make([]uint8, ImageSize)
		copy(out, img)
		return out
	}
	rad := angleDeg * math.Pi / 180.0
	cosA := math.Cos(rad)
	sinA := math.Sin(rad)
	const cx, cy = 13.5, 13.5

	out := make([]uint8, ImageSize)
	for y := range ImageSide {
		for x := range ImageSide {
			// Inverse transform from destination (x, y) to source (sx, sy).
			tx := float64(x) - dx - cx
			ty := float64(y) - dy - cy
			sx := cosA*tx - sinA*ty + cx
			sy := sinA*tx + cosA*ty + cy
			out[y*ImageSide+x] = sampleBilinear(img, ImageSide, ImageSide, sx, sy)
		}
	}
	return out
}

func sampleBilinear(img []uint8, w, h int, x, y float64) uint8 {
	if x < -0.5 || y < -0.5 || x > float64(w)-0.5 || y > float64(h)-0.5 {
		return 0
	}
	x0 := int(math.Floor(x))
	y0 := int(math.Floor(y))
	fx := x - float64(x0)
	fy := y - float64(y0)

	at := func(ix, iy int) float64 {
		if ix < 0 || iy < 0 || ix >= w || iy >= h {
			return 0
		}
		return float64(img[iy*w+ix])
	}

	v00 := at(x0, y0)
	v10 := at(x0+1, y0)
	v01 := at(x0, y0+1)
	v11 := at(x0+1, y0+1)
	val := (1-fy)*((1-fx)*v00+fx*v10) + fy*((1-fx)*v01+fx*v11)
	return uint8(clamp(math.Round(val), 0, 255))
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// Augment applies random rotation [-maxRot, +maxRot] and integer shift [-maxShift, +maxShift].
func Augment(photos [][]uint8, rng *rand.Rand, maxRot float64, maxShift int) [][]uint8 {
	if maxRot == 0 && maxShift == 0 {
		return photos
	}
	out := make([][]uint8, len(photos))
	for i, p := range photos {
		angle := (rng.Float64()*2 - 1) * maxRot
		var dx, dy float64
		if maxShift > 0 {
			span := 2*maxShift + 1
			dx = float64(rng.IntN(span) - maxShift)
			dy = float64(rng.IntN(span) - maxShift)
		}
		out[i] = RotateShift28(p, angle, dx, dy)
	}
	return out
}

// Alter applies deterministic rotation and stroke thickness (3x3 dilation for >0, erosion for <0).
func Alter(photos [][]uint8, rotation float64, thickness int) [][]uint8 {
	if rotation == 0 && thickness == 0 {
		return photos
	}
	out := make([][]uint8, len(photos))
	for i, p := range photos {
		cur := RotateShift28(p, rotation, 0, 0)
		if thickness > 0 {
			for range thickness {
				cur = morph3x3(cur, true)
			}
		} else if thickness < 0 {
			for range -thickness {
				cur = morph3x3(cur, false)
			}
		}
		out[i] = cur
	}
	return out
}

func morph3x3(img []uint8, dilate bool) []uint8 {
	out := make([]uint8, ImageSize)
	for y := range ImageSide {
		for x := range ImageSide {
			best := img[y*ImageSide+x]
			for ky := -1; ky <= 1; ky++ {
				ny := y + ky
				if ny < 0 || ny >= ImageSide {
					continue
				}
				for kx := -1; kx <= 1; kx++ {
					nx := x + kx
					if nx < 0 || nx >= ImageSide {
						continue
					}
					v := img[ny*ImageSide+nx]
					if dilate && v > best {
						best = v
					} else if !dilate && v < best {
						best = v
					}
				}
			}
			out[y*ImageSide+x] = best
		}
	}
	return out
}

// AddNoise adds zero-mean Gaussian noise with standard deviation sigma and clamps to [0, 1].
func AddNoise(X *mat.Dense, sigma float64, rng *rand.Rand) *mat.Dense {
	r, c := X.Dims()
	if sigma <= 0 {
		return X
	}
	out := mat.NewDense(r, c, nil)
	out.Copy(X)
	raw := out.RawMatrix().Data
	for i, v := range raw {
		raw[i] = clamp(v+rng.NormFloat64()*sigma, 0, 1)
	}
	return out
}

// PrepareDrawing turns a mouse-drawn grayscale canvas (width x height) into a 28x28
// MNIST-style image: crops bounding box, scales longest side to 20px, pastes centered
// on 28x28, and shifts by center of mass to (13.5, 13.5).
func PrepareDrawing(buf []uint8, width, height int) ([]uint8, bool) {
	if len(buf) < width*height || width <= 0 || height <= 0 {
		return nil, false
	}
	minX, minY := width, height
	maxX, maxY := -1, -1
	for y := range height {
		for x := range width {
			if buf[y*width+x] > 0 {
				if x < minX {
					minX = x
				}
				if y < minY {
					minY = y
				}
				if x > maxX {
					maxX = x
				}
				if y > maxY {
					maxY = y
				}
			}
		}
	}
	if maxX < minX || maxY < minY {
		return nil, false
	}

	cw := maxX - minX + 1
	ch := maxY - minY + 1
	crop := make([]uint8, cw*ch)
	for y := range ch {
		copy(crop[y*cw:(y+1)*cw], buf[(minY+y)*width+minX:(minY+y)*width+minX+cw])
	}

	scale := 20.0 / float64(max(cw, ch))
	nw := max(1, int(math.Round(float64(cw)*scale)))
	nh := max(1, int(math.Round(float64(ch)*scale)))

	centered := make([]uint8, ImageSize)
	ox := (ImageSide - nw) / 2
	oy := (ImageSide - nh) / 2
	for y := range nh {
		sy := (float64(y)+0.5)*float64(ch)/float64(nh) - 0.5
		for x := range nw {
			sx := (float64(x)+0.5)*float64(cw)/float64(nw) - 0.5
			centered[(oy+y)*ImageSide+(ox+x)] = sampleBilinear(crop, cw, ch, sx, sy)
		}
	}

	var sum, sumX, sumY float64
	for y := range ImageSide {
		for x := range ImageSide {
			v := float64(centered[y*ImageSide+x])
			sum += v
			sumX += float64(x) * v
			sumY += float64(y) * v
		}
	}
	if sum == 0 {
		return nil, false
	}
	dx := math.Round(13.5 - sumX/sum)
	dy := math.Round(13.5 - sumY/sum)
	return RotateShift28(centered, 0, dx, dy), true
}
