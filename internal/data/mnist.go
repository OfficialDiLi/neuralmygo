package data

import (
	"context"
	"fmt"
	"image"
	"image/png"
	"io"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"time"

	"neuralmygo/internal/npz"
	"neuralmygo/internal/storage"
)

const (
	MNISTURL  = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
	MNISTSize = 11_490_434
	ImageSide = 28
	ImageSize = ImageSide * ImageSide
)

// MNISTDataset holds the raw 28x28 grayscale images and digit labels.
type MNISTDataset struct {
	XTrain [][]uint8
	YTrain []int
	XTest  [][]uint8
	YTest  []int
}

// DownloadMNIST downloads mnist.npz once (if not already present) and decodes it.
func DownloadMNIST(ctx context.Context, paths storage.Paths, progress func(float64)) (MNISTDataset, error) {
	if _, err := os.Stat(paths.MNISTFile); os.IsNotExist(err) {
		if err := os.MkdirAll(filepath.Dir(paths.MNISTFile), 0o755); err != nil {
			return MNISTDataset{}, err
		}
		partial := paths.MNISTFile + ".partial"
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, MNISTURL, nil)
		if err != nil {
			return MNISTDataset{}, err
		}
		client := &http.Client{Timeout: 60 * time.Second}
		resp, err := client.Do(req)
		if err != nil {
			return MNISTDataset{}, err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return MNISTDataset{}, fmt.Errorf("data: download mnist HTTP %d", resp.StatusCode)
		}

		f, err := os.Create(partial)
		if err != nil {
			return MNISTDataset{}, err
		}
		total := resp.ContentLength
		var written int64
		buf := make([]byte, 64*1024)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if _, wErr := f.Write(buf[:n]); wErr != nil {
					_ = f.Close()
					_ = os.Remove(partial)
					return MNISTDataset{}, wErr
				}
				written += int64(n)
				if progress != nil && total > 0 {
					progress(float64(written) / float64(total))
				}
			}
			if readErr == io.EOF {
				break
			}
			if readErr != nil {
				_ = f.Close()
				_ = os.Remove(partial)
				return MNISTDataset{}, readErr
			}
		}
		if err := f.Close(); err != nil {
			_ = os.Remove(partial)
			return MNISTDataset{}, err
		}
		if err := os.Rename(partial, paths.MNISTFile); err != nil {
			_ = os.Remove(partial)
			return MNISTDataset{}, err
		}
	}

	arrays, err := npz.ReadNPZ(paths.MNISTFile)
	if err != nil {
		return MNISTDataset{}, err
	}
	xTrain, yTrain, err := decodeSplit(arrays, "x_train", "y_train")
	if err != nil {
		return MNISTDataset{}, err
	}
	xTest, yTest, err := decodeSplit(arrays, "x_test", "y_test")
	if err != nil {
		return MNISTDataset{}, err
	}
	return MNISTDataset{
		XTrain: xTrain,
		YTrain: yTrain,
		XTest:  xTest,
		YTest:  yTest,
	}, nil
}

func decodeSplit(arrays map[string]npz.Array, xKey, yKey string) ([][]uint8, []int, error) {
	xArr, ok := arrays[xKey]
	if !ok {
		return nil, nil, fmt.Errorf("data: missing %s in mnist.npz", xKey)
	}
	yArr, ok := arrays[yKey]
	if !ok {
		return nil, nil, fmt.Errorf("data: missing %s in mnist.npz", yKey)
	}
	rawX, err := xArr.AsUint8()
	if err != nil {
		return nil, nil, err
	}
	rawY, err := yArr.AsInt64()
	if err != nil {
		return nil, nil, err
	}
	n := len(rawY)
	if len(rawX) < n*ImageSize {
		return nil, nil, fmt.Errorf("data: %s length %d < %d*%d", xKey, len(rawX), n, ImageSize)
	}
	photos := make([][]uint8, n)
	digits := make([]int, n)
	for i := range n {
		p := make([]uint8, ImageSize)
		copy(p, rawX[i*ImageSize:(i+1)*ImageSize])
		photos[i] = p
		digits[i] = int(rawY[i])
	}
	return photos, digits, nil
}

// SaveCollection writes train and test PNGs + quick-copy .npz files atomically.
// perDigit <= 0 or testPerDigit <= 0 saves all available photos for that split.
func SaveCollection(paths storage.Paths, ds MNISTDataset, perDigit, testPerDigit int, progress func(float64)) (int, int, error) {
	rng := rand.New(rand.NewPCG(42, 0))
	trainChosen := selectIndices(ds.YTrain, perDigit, rng)
	testChosen := selectIndices(ds.YTest, testPerDigit, rng)
	total := len(trainChosen) + len(testChosen)

	report := func(done int) {
		if progress != nil && total > 0 {
			progress(float64(done) / float64(total))
		}
	}

	if err := savePhotosSplit(paths, "train", ds.XTrain, ds.YTrain, trainChosen, func(n int) {
		report(n)
	}); err != nil {
		return 0, 0, err
	}
	if err := savePhotosSplit(paths, "test", ds.XTest, ds.YTest, testChosen, func(n int) {
		report(len(trainChosen) + n)
	}); err != nil {
		return 0, 0, err
	}
	report(total)
	return len(trainChosen), len(testChosen), nil
}

func selectIndices(digits []int, perDigit int, rng *rand.Rand) []int {
	var chosen []int
	for d := range 10 {
		var avail []int
		for idx, label := range digits {
			if label == d {
				avail = append(avail, idx)
			}
		}
		if perDigit > 0 && perDigit < len(avail) {
			perm := rng.Perm(len(avail))
			picked := make([]int, perDigit)
			for i := range perDigit {
				picked[i] = avail[perm[i]]
			}
			sort.Ints(picked)
			avail = picked
		}
		chosen = append(chosen, avail...)
	}
	return chosen
}

func savePhotosSplit(paths storage.Paths, split string, photos [][]uint8, digits []int, chosen []int, progress func(int)) error {
	folder := filepath.Join(paths.PhotosDir, split)
	newFolder := filepath.Join(paths.PhotosDir, split+".new")
	oldFolder := filepath.Join(paths.PhotosDir, split+".old")
	newCopy := filepath.Join(paths.PhotosDir, split+".new.npz")
	quickCopy := QuickCopyPath(paths, split)

	_ = os.RemoveAll(newFolder)
	_ = os.RemoveAll(oldFolder)
	for d := range 10 {
		if err := os.MkdirAll(filepath.Join(newFolder, strconv.Itoa(d)), 0o755); err != nil {
			return err
		}
	}

	flatPhotos := make([]uint8, len(chosen)*ImageSize)
	flatDigits := make([]int64, len(chosen))
	for k, idx := range chosen {
		img := photos[idx]
		digit := digits[idx]
		copy(flatPhotos[k*ImageSize:(k+1)*ImageSize], img)
		flatDigits[k] = int64(digit)

		pngPath := filepath.Join(newFolder, strconv.Itoa(digit), fmt.Sprintf("mnist_%05d.png", idx))
		if err := writeGrayPNG(pngPath, img); err != nil {
			return err
		}
		if progress != nil && k%500 == 0 {
			progress(k)
		}
	}

	if err := npz.WriteNPZ(newCopy, map[string]npz.Array{
		"photos": npz.FromUint8(flatPhotos, len(chosen), ImageSide, ImageSide),
		"digits": npz.FromInt64(flatDigits, len(chosen)),
	}, true); err != nil {
		return err
	}

	if _, err := os.Stat(folder); err == nil {
		if err := os.Rename(folder, oldFolder); err != nil {
			return err
		}
	}
	if err := os.Rename(newFolder, folder); err != nil {
		return err
	}
	if err := os.Rename(newCopy, quickCopy); err != nil {
		return err
	}
	_ = os.RemoveAll(oldFolder)
	return nil
}

func writeGrayPNG(path string, pixels []uint8) error {
	img := &image.Gray{
		Pix:    pixels,
		Stride: ImageSide,
		Rect:   image.Rect(0, 0, ImageSide, ImageSide),
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	encErr := png.Encode(f, img)
	closeErr := f.Close()
	if encErr != nil {
		return encErr
	}
	return closeErr
}

// QuickCopyPath returns data/photos/<split>.npz.
func QuickCopyPath(paths storage.Paths, split string) string {
	return filepath.Join(paths.PhotosDir, split+".npz")
}

// CountPhotos counts PNG files under data/photos/<split>/<digit>/*.png.
func CountPhotos(paths storage.Paths, split string) int {
	matches, err := filepath.Glob(filepath.Join(paths.PhotosDir, split, "*", "*.png"))
	if err != nil {
		return 0
	}
	return len(matches)
}

// LoadPhotos loads the "train" or "test" split, preferring the quick-copy .npz
// unless PNG directories were modified more recently.
func LoadPhotos(paths storage.Paths, split string) ([][]uint8, []int, error) {
	folder := filepath.Join(paths.PhotosDir, split)
	copyPath := QuickCopyPath(paths, split)

	if copyInfo, err := os.Stat(copyPath); err == nil {
		if isQuickCopyFresh(folder, copyInfo.ModTime()) {
			arrays, err := npz.ReadNPZ(copyPath)
			if err == nil {
				photos, digits, decErr := decodeSplit(arrays, "photos", "digits")
				if decErr == nil {
					return photos, digits, nil
				}
			}
		}
	}

	var photos [][]uint8
	var digits []int
	for d := range 10 {
		pattern := filepath.Join(folder, strconv.Itoa(d), "*.png")
		files, err := filepath.Glob(pattern)
		if err != nil {
			return nil, nil, err
		}
		sort.Strings(files)
		for _, file := range files {
			px, err := readGrayPNG28(file)
			if err != nil {
				return nil, nil, err
			}
			photos = append(photos, px)
			digits = append(digits, d)
		}
	}
	if len(photos) == 0 {
		return nil, nil, fmt.Errorf("data: no photos in %s (download them first)", folder)
	}

	flatPhotos := make([]uint8, len(photos)*ImageSize)
	flatDigits := make([]int64, len(digits))
	for i, p := range photos {
		copy(flatPhotos[i*ImageSize:(i+1)*ImageSize], p)
		flatDigits[i] = int64(digits[i])
	}
	_ = npz.WriteNPZ(copyPath, map[string]npz.Array{
		"photos": npz.FromUint8(flatPhotos, len(photos), ImageSide, ImageSide),
		"digits": npz.FromInt64(flatDigits, len(digits)),
	}, true)
	return photos, digits, nil
}

func isQuickCopyFresh(folder string, copyMtime time.Time) bool {
	fInfo, err := os.Stat(folder)
	if err != nil || copyMtime.Before(fInfo.ModTime()) {
		return false
	}
	for d := range 10 {
		sub := filepath.Join(folder, strconv.Itoa(d))
		if sInfo, err := os.Stat(sub); err == nil {
			if copyMtime.Before(sInfo.ModTime()) {
				return false
			}
		}
	}
	return true
}

func readGrayPNG28(path string) ([]uint8, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	out := make([]uint8, ImageSize)
	for y := range ImageSide {
		for x := range ImageSide {
			sx := b.Min.X + x
			sy := b.Min.Y + y
			if sx < b.Max.X && sy < b.Max.Y {
				r, g, bl, _ := img.At(sx, sy).RGBA()
				lum := (19595*r + 38470*g + 7471*bl + 1<<15) >> 24
				out[y*ImageSide+x] = uint8(lum)
			}
		}
	}
	return out, nil
}
