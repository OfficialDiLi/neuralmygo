package npz

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

var npyMagic = []byte("\x93NUMPY")

// Array represents a NumPy N-dimensional array decoded from or encoded to .npy.
type Array struct {
	DType string
	Shape []int
	Raw   []byte
}

// NumElements returns the total number of elements in the array.
func (a Array) NumElements() int {
	if len(a.Shape) == 0 {
		return 1
	}
	n := 1
	for _, d := range a.Shape {
		n *= d
	}
	return n
}

// FromFloat32 creates a <f4 Array from a float32 slice.
func FromFloat32(data []float32, shape ...int) Array {
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return Array{DType: "<f4", Shape: cloneShape(shape, len(data)), Raw: raw}
}

// FromFloat64 creates a <f8 Array from a float64 slice.
func FromFloat64(data []float64, shape ...int) Array {
	raw := make([]byte, len(data)*8)
	for i, v := range data {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
	}
	return Array{DType: "<f8", Shape: cloneShape(shape, len(data)), Raw: raw}
}

// FromUint8 creates a |u1 Array from a uint8 slice.
func FromUint8(data []uint8, shape ...int) Array {
	raw := make([]byte, len(data))
	copy(raw, data)
	return Array{DType: "|u1", Shape: cloneShape(shape, len(data)), Raw: raw}
}

// FromInt64 creates a <i8 Array from an int64 slice.
func FromInt64(data []int64, shape ...int) Array {
	raw := make([]byte, len(data)*8)
	for i, v := range data {
		binary.LittleEndian.PutUint64(raw[i*8:], uint64(v))
	}
	return Array{DType: "<i8", Shape: cloneShape(shape, len(data)), Raw: raw}
}

// FromString creates a 0-D NumPy Unicode string scalar (<U<n>).
func FromString(s string) Array {
	runes := []rune(s)
	n := max(len(runes), 1)
	raw := make([]byte, n*4)
	for i, r := range runes {
		binary.LittleEndian.PutUint32(raw[i*4:], uint32(r))
	}
	return Array{
		DType: fmt.Sprintf("<U%d", n),
		Shape: []int{},
		Raw:   raw,
	}
}

func cloneShape(shape []int, fallback int) []int {
	if len(shape) == 0 {
		return []int{fallback}
	}
	out := make([]int, len(shape))
	copy(out, shape)
	return out
}

// AsFloat64 decodes numeric arrays (<f4, <f8, |u1, <i8, <i4) into []float64.
func (a Array) AsFloat64() ([]float64, error) {
	n := a.NumElements()
	out := make([]float64, n)
	switch a.DType {
	case "<f8":
		if len(a.Raw) < n*8 {
			return nil, fmt.Errorf("npz: truncated <f8 buffer")
		}
		for i := range n {
			out[i] = math.Float64frombits(binary.LittleEndian.Uint64(a.Raw[i*8:]))
		}
	case "<f4":
		if len(a.Raw) < n*4 {
			return nil, fmt.Errorf("npz: truncated <f4 buffer")
		}
		for i := range n {
			out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(a.Raw[i*4:])))
		}
	case "|u1", "u1":
		if len(a.Raw) < n {
			return nil, fmt.Errorf("npz: truncated |u1 buffer")
		}
		for i := range n {
			out[i] = float64(a.Raw[i])
		}
	case "<i8":
		if len(a.Raw) < n*8 {
			return nil, fmt.Errorf("npz: truncated <i8 buffer")
		}
		for i := range n {
			out[i] = float64(int64(binary.LittleEndian.Uint64(a.Raw[i*8:])))
		}
	case "<i4":
		if len(a.Raw) < n*4 {
			return nil, fmt.Errorf("npz: truncated <i4 buffer")
		}
		for i := range n {
			out[i] = float64(int32(binary.LittleEndian.Uint32(a.Raw[i*4:])))
		}
	default:
		return nil, fmt.Errorf("npz: unsupported numeric dtype %q", a.DType)
	}
	return out, nil
}

// AsFloat32 decodes <f4 or <f8 arrays into []float32.
func (a Array) AsFloat32() ([]float32, error) {
	n := a.NumElements()
	out := make([]float32, n)
	switch a.DType {
	case "<f4":
		if len(a.Raw) < n*4 {
			return nil, fmt.Errorf("npz: truncated <f4 buffer")
		}
		for i := range n {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(a.Raw[i*4:]))
		}
	case "<f8":
		if len(a.Raw) < n*8 {
			return nil, fmt.Errorf("npz: truncated <f8 buffer")
		}
		for i := range n {
			out[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(a.Raw[i*8:])))
		}
	default:
		return nil, fmt.Errorf("npz: unsupported float32 dtype %q", a.DType)
	}
	return out, nil
}

// AsUint8 returns a copy of a |u1 array.
func (a Array) AsUint8() ([]uint8, error) {
	if a.DType != "|u1" && a.DType != "u1" {
		return nil, fmt.Errorf("npz: expected |u1 dtype, got %q", a.DType)
	}
	n := a.NumElements()
	if len(a.Raw) < n {
		return nil, fmt.Errorf("npz: truncated |u1 buffer")
	}
	out := make([]uint8, n)
	copy(out, a.Raw[:n])
	return out, nil
}

// AsInt64 decodes integer arrays (<i8, <i4, |u1) into []int64.
func (a Array) AsInt64() ([]int64, error) {
	n := a.NumElements()
	out := make([]int64, n)
	switch a.DType {
	case "<i8":
		if len(a.Raw) < n*8 {
			return nil, fmt.Errorf("npz: truncated <i8 buffer")
		}
		for i := range n {
			out[i] = int64(binary.LittleEndian.Uint64(a.Raw[i*8:]))
		}
	case "<i4":
		if len(a.Raw) < n*4 {
			return nil, fmt.Errorf("npz: truncated <i4 buffer")
		}
		for i := range n {
			out[i] = int64(int32(binary.LittleEndian.Uint32(a.Raw[i*4:])))
		}
	case "|u1", "u1":
		if len(a.Raw) < n {
			return nil, fmt.Errorf("npz: truncated |u1 buffer")
		}
		for i := range n {
			out[i] = int64(a.Raw[i])
		}
	default:
		return nil, fmt.Errorf("npz: unsupported int64 dtype %q", a.DType)
	}
	return out, nil
}

// AsString decodes <U<n> or |S<n> scalar string arrays.
func (a Array) AsString() (string, error) {
	switch {
	case strings.HasPrefix(a.DType, "<U"):
		var runes []rune
		for i := 0; i+4 <= len(a.Raw); i += 4 {
			r := rune(binary.LittleEndian.Uint32(a.Raw[i:]))
			if r == 0 {
				break
			}
			if utf8.ValidRune(r) {
				runes = append(runes, r)
			}
		}
		return string(runes), nil
	case strings.HasPrefix(a.DType, "|S"):
		return strings.TrimRight(string(a.Raw), "\x00"), nil
	default:
		return "", fmt.Errorf("npz: unsupported string dtype %q", a.DType)
	}
}

// ReadNPY reads a NumPy .npy stream (v1.0 or v2.0, C-order).
func ReadNPY(r io.Reader) (Array, error) {
	var magic [6]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return Array{}, fmt.Errorf("npz: read magic: %w", err)
	}
	if !bytes.Equal(magic[:], npyMagic) {
		return Array{}, fmt.Errorf("npz: invalid npy magic %x", magic)
	}
	var ver [2]byte
	if _, err := io.ReadFull(r, ver[:]); err != nil {
		return Array{}, fmt.Errorf("npz: read version: %w", err)
	}

	var headerLen int
	switch ver[0] {
	case 1:
		var l uint16
		if err := binary.Read(r, binary.LittleEndian, &l); err != nil {
			return Array{}, fmt.Errorf("npz: read v1 header len: %w", err)
		}
		headerLen = int(l)
	case 2:
		var l uint32
		if err := binary.Read(r, binary.LittleEndian, &l); err != nil {
			return Array{}, fmt.Errorf("npz: read v2 header len: %w", err)
		}
		headerLen = int(l)
	default:
		return Array{}, fmt.Errorf("npz: unsupported npy version %d.%d", ver[0], ver[1])
	}

	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(r, headerBytes); err != nil {
		return Array{}, fmt.Errorf("npz: read header: %w", err)
	}
	dtype, fortran, shape, err := parseNPYHeader(string(headerBytes))
	if err != nil {
		return Array{}, err
	}
	if fortran {
		return Array{}, fmt.Errorf("npz: fortran_order=True is not supported")
	}
	raw, err := io.ReadAll(r)
	if err != nil {
		return Array{}, fmt.Errorf("npz: read body: %w", err)
	}
	return Array{DType: dtype, Shape: shape, Raw: raw}, nil
}

// WriteNPY writes an Array in NumPy .npy v1.0 format.
func WriteNPY(w io.Writer, a Array) error {
	shapeStr := formatShape(a.Shape)
	header := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': %s, }", a.DType, shapeStr)
	// v1.0 preamble is 10 bytes (6 magic + 2 version + 2 header_len).
	// Pad header with spaces and trailing '\n' to a 64-byte alignment boundary.
	total := 10 + len(header) + 1
	pad := (64 - (total % 64)) % 64
	header += strings.Repeat(" ", pad) + "\n"

	if _, err := w.Write(npyMagic); err != nil {
		return err
	}
	if _, err := w.Write([]byte{1, 0}); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint16(len(header))); err != nil {
		return err
	}
	if _, err := io.WriteString(w, header); err != nil {
		return err
	}
	_, err := w.Write(a.Raw)
	return err
}

func formatShape(shape []int) string {
	switch len(shape) {
	case 0:
		return "()"
	case 1:
		return fmt.Sprintf("(%d,)", shape[0])
	default:
		parts := make([]string, len(shape))
		for i, d := range shape {
			parts[i] = strconv.Itoa(d)
		}
		return "(" + strings.Join(parts, ", ") + ")"
	}
}

var (
	reDescr   = regexp.MustCompile(`'descr'\s*:\s*'([^']+)'`)
	reFortran = regexp.MustCompile(`'fortran_order'\s*:\s*(True|False)`)
	reShape   = regexp.MustCompile(`'shape'\s*:\s*\(([^)]*)\)`)
)

func parseNPYHeader(h string) (dtype string, fortran bool, shape []int, err error) {
	mDescr := reDescr.FindStringSubmatch(h)
	if len(mDescr) != 2 {
		return "", false, nil, fmt.Errorf("npz: missing descr in header %q", h)
	}
	dtype = mDescr[1]

	mFort := reFortran.FindStringSubmatch(h)
	if len(mFort) == 2 && mFort[1] == "True" {
		fortran = true
	}

	mShape := reShape.FindStringSubmatch(h)
	if len(mShape) != 2 {
		return "", false, nil, fmt.Errorf("npz: missing shape in header %q", h)
	}
	rawDims := strings.TrimSpace(mShape[1])
	if rawDims == "" {
		return dtype, fortran, []int{}, nil
	}
	for _, part := range strings.Split(rawDims, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		d, err := strconv.Atoi(part)
		if err != nil {
			return "", false, nil, fmt.Errorf("npz: invalid shape dim %q: %w", part, err)
		}
		shape = append(shape, d)
	}
	return dtype, fortran, shape, nil
}
