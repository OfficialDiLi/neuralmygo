package main

import (
	"testing"

	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/storage"
	appgui "neuralmygo/internal/ui"
)

func TestAppShell(t *testing.T) {
	app := appgui.NewApp(storage.NewPaths(t.TempDir()))
	tt := ui.NewTester(app.View, 1280, 800)

	if !tt.HasText("1 · Data") {
		t.Fatalf("expected Data tab in %q", tt.Texts())
	}
	if !tt.HasText("No photos downloaded yet") {
		t.Fatalf("expected empty dataset prompt in %q", tt.Texts())
	}

	if err := tt.Click("Assistant (F2)"); err != nil {
		t.Fatalf("click Assistant: %v", err)
	}
	if !app.AssistantOpen || !tt.HasText("Assistant") {
		t.Fatalf("expected Assistant panel to open")
	}

	if err := tt.Click("2 · Training"); err != nil {
		t.Fatalf("click Training tab: %v", err)
	}
	if app.ActiveTab != 1 || !tt.HasText("Start training") {
		t.Fatalf("expected ActiveTab=1 with Training view, got %d (%q)", app.ActiveTab, tt.Texts())
	}

	if err := tt.Click("3 · Evaluation"); err != nil {
		t.Fatalf("click Evaluation tab: %v", err)
	}
	if app.ActiveTab != 2 || !tt.HasText("Evaluation unavailable") {
		t.Fatalf("expected ActiveTab=2 with Evaluation view, got %d (%q)", app.ActiveTab, tt.Texts())
	}

	if err := tt.Click("4 · Draw & Lab"); err != nil {
		t.Fatalf("click Draw & Lab tab: %v", err)
	}
	if app.ActiveTab != 3 || !tt.HasText("No model loaded") {
		t.Fatalf("expected ActiveTab=3 with Draw view, got %d (%q)", app.ActiveTab, tt.Texts())
	}

	if err := tt.Click("5 · Inside the Network"); err != nil {
		t.Fatalf("click Inside tab: %v", err)
	}
	if app.ActiveTab != 4 || !tt.HasText("Inside the network unavailable") {
		t.Fatalf("expected ActiveTab=4 with Inside view, got %d (%q)", app.ActiveTab, tt.Texts())
	}

	if err := tt.Click("6 · Info"); err != nil {
		t.Fatalf("click Info tab: %v", err)
	}
	if app.ActiveTab != 5 || !tt.HasText("CLI Subcommands") {
		t.Fatalf("expected ActiveTab=5 with Info view, got %d (%q)", app.ActiveTab, tt.Texts())
	}
}
