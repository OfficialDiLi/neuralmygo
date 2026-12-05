package assistant

import "fmt"

// Advice is a contextual recommendation generated from AppState.
type Advice struct {
	Title string
	Body  string
	Level string // "info", "warn", "good"
}

// Advise evaluates diagnostic rules against the current AppState.
func Advise(s AppState) []Advice {
	var out []Advice

	if s.TrainCount == 0 || s.TestCount == 0 {
		out = append(out, Advice{
			Title: "Download MNIST first",
			Body:  "Go to Tab 1 · Data and click \"Download the photos\" to fetch the 28×28 digit dataset.",
			Level: "warn",
		})
		return out
	}

	if s.Exploded {
		out = append(out, Advice{
			Title: "Weights exploded (NaN / Inf)",
			Body:  "Lower the learning rate (e.g. 0.05 or 0.02), click \"New network\", and restart training.",
			Level: "warn",
		})
	}

	if !s.HasModel && s.Epochs == 0 {
		out = append(out, Advice{
			Title: "Ready to train",
			Body:  fmt.Sprintf("You have %d training photos and %d test photos. Open Tab 2 · Training and click \"Start training\".", s.TrainCount, s.TestCount),
			Level: "info",
		})
		return out
	}

	if s.Epochs > 0 && !s.Exploded {
		gap := s.TrainAcc - s.ValAcc
		if gap > 0.12 {
			out = append(out, Advice{
				Title: "Overfitting detected",
				Body:  fmt.Sprintf("Train accuracy (%.1f%%) is %.1f%% higher than validation (%.1f%%). Try adding dropout (0.2) or rotation/noise augmentation.", s.TrainAcc*100, gap*100, s.ValAcc*100),
				Level: "warn",
			})
		} else if s.ValAcc >= 0.90 {
			out = append(out, Advice{
				Title: "Strong validation accuracy",
				Body:  fmt.Sprintf("Validation accuracy reached %.1f%%. Try Tab 3 · Evaluation, Tab 4 · Draw & Lab, or Tab 5 · Inside the Network.", s.ValAcc*100),
				Level: "good",
			})
		}
	}

	if s.Tab == "Draw & Lab" && s.LabChanged && s.LabOrigAcc > 0 {
		diff := (s.LabModAcc - s.LabOrigAcc) * 100
		out = append(out, Advice{
			Title: "Lab modification impact",
			Body:  fmt.Sprintf("Test accuracy changed by %+.1f%% (%.1f%% → %.1f%%).", diff, s.LabOrigAcc*100, s.LabModAcc*100),
			Level: "info",
		})
	}

	if len(out) == 0 {
		out = append(out, Advice{
			Title: "Explore the tabs",
			Body:  "Use Tab 2 to train, Tab 3 to stress-test with noise/rotation, Tab 4 to draw digits, and Tab 5 to inspect layer math.",
			Level: "info",
		})
	}
	return out
}
