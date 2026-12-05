package ui

import (
	"testing"

	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/nn"
	"neuralmygo/internal/storage"
)

func makeTestPhotos(n int) ([][]uint8, []int) {
	photos := make([][]uint8, n)
	digits := make([]int, n)
	for i := range n {
		buf := make([]uint8, 784)
		d := i % 10
		digits[i] = d
		for p := range 28 {
			buf[(d*2+4)*28+p] = 200
		}
		photos[i] = buf
	}
	return photos, digits
}

func TestPickModeAndAssistant(t *testing.T) {
	app := NewApp(storage.NewPaths(t.TempDir()))
	tt := ui.NewTester(app.View, 1280, 800)

	if err := tt.Click("Pick (F1)"); err != nil {
		t.Fatalf("click Pick: %v", err)
	}
	if !app.PickMode {
		t.Fatalf("expected PickMode=true after clicking Pick (F1)")
	}

	if err := tt.Click("2 · Training"); err != nil {
		t.Fatalf("click Training tab: %v", err)
	}

	// Clicking a pickable control in PickMode should open Assistant with that topic.
	if err := tt.Click("Explain: cosine"); err != nil {
		t.Fatalf("click Explain: cosine in pick mode: %v", err)
	}
	if app.PickMode {
		t.Fatalf("expected PickMode to turn off after picking a control")
	}
	if !app.AssistantOpen || app.PickedTopic != "cosine" {
		t.Fatalf("expected AssistantOpen=true and PickedTopic=%q, got open=%v topic=%q", "cosine", app.AssistantOpen, app.PickedTopic)
	}
	if !tt.HasText("Cosine LR") {
		t.Fatalf("expected Assistant explanation for cosine in %q", tt.Texts())
	}

	if err := tt.Click("Close"); err != nil {
		t.Fatalf("click Close: %v", err)
	}
	if app.AssistantOpen {
		t.Fatalf("expected AssistantOpen=false after Close")
	}
}

func TestTabsWithModelAndPhotos(t *testing.T) {
	paths := storage.NewPaths(t.TempDir())
	net, err := nn.New([]int{784, 8, 10}, "relu", 1.0, 42)
	if err != nil {
		t.Fatalf("new net: %v", err)
	}
	if err := net.Save(paths.ModelFile); err != nil {
		t.Fatalf("save model: %v", err)
	}

	app := NewApp(paths)
	app.TrainPhotos, app.TrainDigits = makeTestPhotos(20)
	app.TestPhotos, app.TestDigits = makeTestPhotos(20)
	app.PhotosLoaded = true
	app.Data.recompute(app.TrainPhotos, app.TrainDigits, app.TestDigits)

	tt := ui.NewTester(app.View, 1280, 800)

	// Tab 1: Data
	if !tt.HasText("Photos per digit (train)") {
		t.Fatalf("expected Data charts when photos loaded, got %q", tt.Texts())
	}

	// Tab 3: Evaluation
	if err := tt.Click("3 · Evaluation"); err != nil {
		t.Fatalf("click Evaluation: %v", err)
	}
	if !tt.HasText("Confusion matrix") {
		t.Fatalf("expected Confusion matrix in Evaluation tab, got %q", tt.Texts())
	}

	// Tab 4: Draw & Lab
	if err := tt.Click("4 · Draw & Lab"); err != nil {
		t.Fatalf("click Draw & Lab: %v", err)
	}
	if !tt.HasText("Network Lab") {
		t.Fatalf("expected Network Lab in Draw tab, got %q", tt.Texts())
	}

	// Tab 5: Inside the Network
	if err := tt.Click("5 · Inside the Network"); err != nil {
		t.Fatalf("click Inside: %v", err)
	}
	if !tt.HasText("Neuron math (hover a column)") {
		t.Fatalf("expected Neuron math in Inside tab, got %q", tt.Texts())
	}

	// Tab 6: Info
	if err := tt.Click("6 · Info"); err != nil {
		t.Fatalf("click Info: %v", err)
	}
	if !tt.HasText("Yahaya Minkail") {
		t.Fatalf("expected author in Info tab, got %q", tt.Texts())
	}
}
