package cli

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"neuralmygo/internal/data"
	"neuralmygo/internal/nn"
	"neuralmygo/internal/project"
	"neuralmygo/internal/storage"
)

// Run executes a CLI subcommand and returns an error on failure.
func Run(args []string, paths storage.Paths) error {
	if len(args) == 0 {
		printHelp()
		return nil
	}
	cmd := args[0]
	rest := args[1:]

	switch cmd {
	case "--version", "-v", "version":
		fmt.Printf("%s v%s\n", project.Name, project.Version)
		return nil
	case "--help", "-h", "help":
		printHelp()
		return nil
	case "download":
		return runDownload(rest, paths)
	case "explore":
		return runExplore(rest, paths)
	case "train":
		return runTrain(rest, paths)
	case "evaluate":
		return runEvaluate(rest, paths)
	case "reset":
		return runReset(rest, paths)
	default:
		printHelp()
		return fmt.Errorf("unknown command %q", cmd)
	}
}

func printHelp() {
	fmt.Printf(`%s v%s — MNIST neural network in Go + Gonum + MyGo

Usage:
  %s              Open the graphical interface
  %s <command>    Run a step from the terminal

Commands:
  download    Download MNIST and save PNG/NPZ photos (--per-digit 100 --test-per-digit 20 --all)
  explore     Inspect dataset statistics and save exploration.png
  train       Train the network (--epochs 60 --lr 0.05 --hidden 64,32 ...)
  evaluate    Evaluate saved model on test photos (--noise 0 --rotation 0 --thickness 0)
  reset       Delete model and charts (--all for photos too, --yes to skip prompt)
`, project.Name, project.Version, project.Launcher, project.Launcher)
}

func runDownload(args []string, paths storage.Paths) error {
	fs := flag.NewFlagSet("download", flag.ContinueOnError)
	perDigit := fs.Int("per-digit", 100, "training photos per digit")
	testPerDigit := fs.Int("test-per-digit", 20, "test photos per digit")
	all := fs.Bool("all", false, "save the full MNIST collection (60k train, 10k test)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	ds, err := data.DownloadMNIST(context.Background(), paths, func(frac float64) {
		fmt.Printf("\r  downloading MNIST: %.0f%%", frac*100)
	})
	fmt.Println()
	if err != nil {
		return err
	}

	trN, teN := *perDigit, *testPerDigit
	if *all {
		trN, teN = 0, 0
	}
	savedTrain, savedTest, err := data.SaveCollection(paths, ds, trN, teN, func(frac float64) {
		fmt.Printf("\r  saving photos: %.0f%%", frac*100)
	})
	fmt.Println()
	if err != nil {
		return err
	}
	fmt.Printf("  %d train photos and %d test photos saved in %s\n", savedTrain, savedTest, paths.PhotosDir)
	return nil
}

func runExplore(args []string, paths storage.Paths) error {
	fs := flag.NewFlagSet("explore", flag.ContinueOnError)
	if err := fs.Parse(args); err != nil {
		return err
	}
	trainPhotos, trainDigits, err := data.LoadPhotos(paths, "train")
	if err != nil {
		return err
	}
	testPhotos, testDigits, err := data.LoadPhotos(paths, "test")
	if err != nil {
		return err
	}

	var zeros, total int
	for _, p := range trainPhotos {
		for _, v := range p {
			total++
			if v == 0 {
				zeros++
			}
		}
	}
	fmt.Printf("Photos: %d train, %d test (%dx%d = %d pixels)\n",
		len(trainPhotos), len(testPhotos), data.ImageSide, data.ImageSide, data.ImageSize)
	fmt.Printf("Pixels: %.1f%% completely black (0)\n", float64(zeros)/float64(total)*100)

	chartPath, err := saveExplorationChart(paths, trainDigits, testDigits)
	if err != nil {
		return err
	}
	fmt.Printf("Chart saved: %s\n", chartPath)
	return nil
}

func runTrain(args []string, paths storage.Paths) error {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	epochs := fs.Int("epochs", 60, "number of epochs")
	lr := fs.Float64("lr", 0.05, "learning rate")
	cosine := fs.Bool("cosine", true, "cosine annealing learning rate")
	momentum := fs.Float64("momentum", 0.9, "SGD momentum")
	l2 := fs.Float64("l2", 1e-4, "L2 regularization")
	dropout := fs.Float64("dropout", 0.0, "hidden dropout fraction")
	batch := fs.Int("batch", 32, "mini-batch size")
	noise := fs.Float64("noise", 0.0, "Gaussian noise sigma on training photos")
	rotation := fs.Float64("rotation", 12.0, "max random rotation in degrees")
	shift := fs.Int("shift", 2, "max random pixel shift")
	hiddenStr := fs.String("hidden", "64,32", "comma-separated hidden layer sizes")
	activation := fs.String("activation", "relu", "activation: relu, leaky relu, sigmoid, tanh")
	initScale := fs.Float64("init-scale", 1.0, "initial weight scale")
	seed := fs.Uint64("seed", 0, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	hidden, err := parseHidden(*hiddenStr)
	if err != nil {
		return err
	}
	photos, digits, err := data.LoadPhotos(paths, "train")
	if err != nil {
		return err
	}

	trainer, err := nn.NewTrainer(hidden, *activation, *initScale, *seed, photos, digits)
	if err != nil {
		return err
	}
	fmt.Printf("Network: %v (%s, %d params)\n", trainer.Net.Layers, trainer.Net.Activation, trainer.Net.NumParams())

	for ep := range *epochs {
		curLR := *lr
		if *cosine && *epochs > 1 {
			curLR = 0.001 + 0.5*(*lr-0.001)*(1+math.Cos(math.Pi*float64(ep)/float64(*epochs)))
		}
		m := trainer.RunEpoch(nn.TrainParams{
			LR:       curLR,
			Noise:    *noise,
			Batch:    *batch,
			Momentum: *momentum,
			L2:       *l2,
			Dropout:  *dropout,
			Rotation: *rotation,
			Shift:    *shift,
		})
		if (ep+1)%5 == 0 || ep == 0 || ep == *epochs-1 {
			fmt.Printf("Epoch %3d/%d  lr=%.4f  train_loss=%.4f  val_loss=%.4f  train_acc=%.1f%%  val_acc=%.1f%%\n",
				ep+1, *epochs, curLR, m.TrainLoss, m.ValLoss, m.TrainAcc*100, m.ValAcc*100)
		}
		if trainer.Exploded() {
			return fmt.Errorf("training exploded (NaN/Inf loss) at epoch %d", ep+1)
		}
	}

	if err := trainer.Net.Save(paths.ModelFile); err != nil {
		return err
	}
	fmt.Printf("Model saved: %s\n", paths.ModelFile)

	chartPath, err := saveTrainingChart(paths, trainer.History)
	if err != nil {
		return err
	}
	fmt.Printf("Chart saved: %s\n", chartPath)
	return nil
}

func runEvaluate(args []string, paths storage.Paths) error {
	fs := flag.NewFlagSet("evaluate", flag.ContinueOnError)
	noise := fs.Float64("noise", 0.0, "Gaussian noise sigma")
	rotation := fs.Float64("rotation", 0.0, "rotation angle in degrees")
	thickness := fs.Int("thickness", 0, "stroke thickness (-2..+2)")
	threshold := fs.Float64("threshold", 0.0, "confidence threshold (0..1)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	net, err := nn.Load(paths.ModelFile)
	if err != nil {
		return err
	}
	photos, digits, err := data.LoadPhotos(paths, "test")
	if err != nil {
		return err
	}

	_, P := nn.TestOn(net, photos, *noise, *rotation, *thickness)
	Y := data.OneHot(digits)
	loss := nn.Loss(P, Y)
	acc := nn.Accuracy(P, digits)

	r, c := P.Dims()
	var confSum float64
	var errors, veryConfErrors, abstained int
	for i := range r {
		bestIdx := 0
		bestProb := P.At(i, 0)
		for j := 1; j < c; j++ {
			if v := P.At(i, j); v > bestProb {
				bestProb = v
				bestIdx = j
			}
		}
		confSum += bestProb
		if bestProb < *threshold {
			abstained++
			continue
		}
		if bestIdx != digits[i] {
			errors++
			if bestProb > 0.90 {
				veryConfErrors++
			}
		}
	}

	fmt.Printf("Test accuracy: %.2f%% (%d photos)\n", acc*100, r)
	fmt.Printf("Test loss: %.4f  |  Avg confidence: %.1f%%  |  Errors: %d (very confident >90%%: %d)\n",
		loss, (confSum/float64(r))*100, errors, veryConfErrors)
	if *threshold > 0 {
		fmt.Printf("Abstained (< %.0f%%): %d\n", *threshold*100, abstained)
	}

	noiseCurve, rotCurve := nn.Robustness(net, photos, digits)
	chartPath, err := saveEvaluationChart(paths, noiseCurve, rotCurve)
	if err != nil {
		return err
	}
	fmt.Printf("Chart saved: %s\n", chartPath)
	return nil
}

func runReset(args []string, paths storage.Paths) error {
	fs := flag.NewFlagSet("reset", flag.ContinueOnError)
	all := fs.Bool("all", false, "delete photos too")
	yes := fs.Bool("yes", false, "skip confirmation")
	if err := fs.Parse(args); err != nil {
		return err
	}

	targets := paths.ToDelete(*all)
	if len(targets) == 0 {
		fmt.Println("Nothing to delete.")
		return nil
	}
	if !*yes {
		fmt.Printf("Will delete:\n")
		for _, t := range targets {
			fmt.Printf("  - %s\n", t)
		}
		fmt.Print("Proceed? [y/N]: ")
		reader := bufio.NewReader(os.Stdin)
		line, _ := reader.ReadString('\n')
		ans := strings.ToLower(strings.TrimSpace(line))
		if ans != "y" && ans != "yes" {
			fmt.Println("Canceled.")
			return nil
		}
	}
	if err := paths.Reset(*all); err != nil {
		return err
	}
	fmt.Println("Reset complete.")
	return nil
}

func parseHidden(s string) ([]int, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid hidden layer size %q", p)
		}
		out = append(out, v)
	}
	return out, nil
}
