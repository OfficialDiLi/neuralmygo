package ui

import (
	"os"

	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/assistant"
)

func (a *App) snapshotState() assistant.AppState {
	tabNames := []string{"Data", "Training", "Evaluation", "Draw & Lab", "Inside", "Info"}
	tabName := ""
	if a.ActiveTab >= 0 && a.ActiveTab < len(tabNames) {
		tabName = tabNames[a.ActiveTab]
	}

	_, err := os.Stat(a.Paths.ModelFile)
	hasModel := err == nil

	a.Training.mu.RLock()
	running := a.Training.Running
	paused := a.Training.Paused
	snap := a.Training.Snapshot
	trainer := a.Training.Trainer
	a.Training.mu.RUnlock()

	var epochs int
	var trainAcc, valAcc float64
	var exploded bool
	if trainer != nil {
		exploded = trainer.Exploded()
	}
	if snap != nil && len(snap.History.ValAcc) > 0 {
		epochs = len(snap.History.ValAcc)
		trainAcc = snap.History.TrainAcc[epochs-1]
		valAcc = snap.History.ValAcc[epochs-1]
	}

	a.Draw.Lab.mu.RLock()
	labChanged := len(a.Draw.Lab.Changes) > 0 || a.Draw.Lab.WeightNoise > 0 || a.Draw.Lab.Pruning > 0 || a.Draw.Lab.Temperature != 1.0
	labOrig := a.Draw.Lab.OrigAcc
	labMod := a.Draw.Lab.ModAcc
	a.Draw.Lab.mu.RUnlock()

	return assistant.AppState{
		Tab:             tabName,
		TrainCount:      len(a.TrainPhotos),
		TestCount:       len(a.TestPhotos),
		HasModel:        hasModel,
		TrainingRunning: running,
		TrainingPaused:  paused,
		Exploded:        exploded,
		Epochs:          epochs,
		TrainAcc:        trainAcc,
		ValAcc:          valAcc,
		LabChanged:      labChanged,
		LabOrigAcc:      labOrig,
		LabModAcc:       labMod,
	}
}

func (a *App) viewAssistantPanel(c *ui.Context) {
	t := c.Theme()
	advice := assistant.Advise(a.snapshotState())
	topics := assistant.Search(a.AssistantQuery)

	ui.Column(c).
		Width(330).
		FillHeight().
		Padding(16).
		Gap(10).
		Background(t.Surface).
		BorderStartWidth(1).
		BorderColor(t.Border).
		Children(func() {
			ui.Row(c).FillWidth().AlignItems(ui.Center).Children(func() {
				ui.Text(c, "Assistant").FontSize(16).Bold()
				ui.Spacer(c)
				if ui.Button(c, "Close").Clicked() {
					a.AssistantOpen = false
				}
			})

			if a.PickMode {
				ui.Column(c).Padding(10).Gap(4).Background(t.Background).Border(1, t.Accent).Radius(6).Children(func() {
					ui.Text(c, "Pick mode active (F1)").FontSize(12).Bold().TextColor(t.Accent)
					ui.Text(c, "Click any topic below or click Pick (F1) again to exit.").FontSize(11).TextColor(t.TextMuted)
				})
			}

			if a.PickedTopic != "" {
				if top, ok := assistant.Explain(a.PickedTopic); ok {
					ui.Column(c).Padding(10).Gap(4).Background(t.Background).Border(1, t.Accent).Radius(6).Children(func() {
						ui.Text(c, top.Title).FontSize(13).Bold()
						ui.Text(c, top.Summary).FontSize(12).TextColor(t.TextMuted)
					})
				}
			}

			sectionTitle(c, "Current advice")
			for _, adv := range advice {
				borderCol := t.Border
				switch adv.Level {
				case "warn":
					borderCol = ui.RGBA(224, 93, 111, 1.0)
				case "good":
					borderCol = ui.RGBA(92, 214, 141, 1.0)
				}
				ui.Column(c).FillWidth().Padding(10).Gap(4).Background(t.Background).Border(1, borderCol).Radius(6).Children(func() {
					ui.Text(c, adv.Title).FontSize(12).Bold()
					ui.Text(c, adv.Body).FontSize(12).TextColor(t.TextMuted)
				})
			}

			sectionTitle(c, "Glossary & search")
			ui.TextInput(c, &a.AssistantQuery).Placeholder("Search concepts (e.g. softmax, pca)...").FillWidth()

			ui.Scroll(c).Grow(1).FillWidth().Children(func() {
				ui.Column(c).FillWidth().Gap(8).Children(func() {
					for _, top := range topics {
						card := ui.Column(c).
							FillWidth().
							Padding(8).
							Gap(2).
							Background(t.Background).
							Border(1, t.Border).
							Radius(6).
							Children(func() {
								ui.Text(c, top.Title).FontSize(12).Bold()
								ui.Text(c, top.Summary).FontSize(11).TextColor(t.TextMuted)
							})
						if card.Clicked() {
							a.PickedTopic = top.Key
							a.PickMode = false
						}
					}
				})
			})
		})
}
