package ui

import (
	"sync"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/data"
	"neuralmygo/internal/storage"
)

var tabLabels = []string{
	"1 · Data",
	"2 · Training",
	"3 · Evaluation",
	"4 · Draw & Lab",
	"5 · Inside the Network",
	"6 · Info",
}

// App holds the full immediate-mode UI state for neuralmygo.
type App struct {
	Paths         storage.Paths
	Window        *mygo.Window
	ActiveTab      int
	PickMode       bool
	AssistantOpen  bool
	AssistantQuery string
	PickedTopic    string

	mu           sync.Mutex
	TrainPhotos  [][]uint8
	TrainDigits  []int
	TestPhotos   [][]uint8
	TestDigits   []int
	PhotosLoaded bool
	PhotosErr    string

	Data     DataState
	Training TrainingState
	Eval     EvalState
	Draw     DrawState
	Inside   InsideState
}

// NewApp creates an App configured for the given storage paths.
func NewApp(paths storage.Paths) *App {
	settings := paths.LoadSettings()
	a := &App{
		Paths:         paths,
		AssistantOpen: settings.Assistant,
		Data: DataState{
			PerDigit:     100,
			TestPerDigit: 20,
		},
		Training: newTrainingState(),
		Eval:     newEvalState(),
		Draw:     newDrawState(),
		Inside:   newInsideState(),
	}
	a.EnsurePhotos()
	return a
}

// SetWindow attaches the MyGo window so background goroutines can call Window.Update.
func (a *App) SetWindow(w *mygo.Window) {
	a.mu.Lock()
	a.Window = w
	a.mu.Unlock()
}

func (a *App) updateUI(fn func()) {
	a.mu.Lock()
	w := a.Window
	a.mu.Unlock()
	if w != nil {
		if fn == nil {
			w.Invalidate()
			return
		}
		w.Update(fn)
	} else if fn != nil {
		fn()
	}
}

// EnsurePhotos loads train and test splits from disk once if not already cached.
func (a *App) EnsurePhotos() {
	if a.PhotosLoaded {
		return
	}
	trP, trD, err := data.LoadPhotos(a.Paths, "train")
	if err != nil {
		a.PhotosErr = err.Error()
		return
	}
	teP, teD, err := data.LoadPhotos(a.Paths, "test")
	if err != nil {
		a.PhotosErr = err.Error()
		return
	}
	a.TrainPhotos = trP
	a.TrainDigits = trD
	a.TestPhotos = teP
	a.TestDigits = teD
	a.PhotosLoaded = true
	a.PhotosErr = ""
	a.Data.recompute(trP, trD, teD)
}

// PhotosChanged clears cached dataset state after a download or reset.
func (a *App) PhotosChanged() {
	a.TrainPhotos = nil
	a.TrainDigits = nil
	a.TestPhotos = nil
	a.TestDigits = nil
	a.PhotosLoaded = false
	a.PhotosErr = ""
	a.Data.clearVisuals()
	a.EnsurePhotos()
	a.Eval.NeedsRefresh = true
	a.Inside.NeedsRefresh = true
}

// ModelChanged notifies downstream tabs (Evaluation, Draw & Lab, Inside) to refresh.
func (a *App) ModelChanged() {
	a.Eval.NeedsRefresh = true
	a.Draw.NeedsModel = true
	a.Inside.NeedsRefresh = true
}

func (a *App) contentWidth(c *ui.Context) float32 {
	w, _ := c.Size()
	if w <= 0 {
		w = 1280
	}
	if a.AssistantOpen {
		w -= 330
	}
	w -= 32 // main body horizontal padding (16 * 2)
	return max(320, w)
}

// View renders the entire application frame on the main thread.
func (a *App) View(c *ui.Context) {
	c.OnShortcut(0, ui.KeyF1, func() {
		a.PickMode = !a.PickMode
	})
	c.OnShortcut(0, ui.KeyF2, func() {
		a.AssistantOpen = !a.AssistantOpen
	})

	t := c.Theme()
	ui.Column(c).Fill().Background(t.Background).Children(func() {
		// Top bar: title + tabs + F1/F2 controls
		ui.Row(c).
			FillWidth().
			Padding(12).
			Gap(12).
			Wrap().
			AlignItems(ui.Center).
			Children(func() {
				ui.Tabs(c, &a.ActiveTab, tabLabels...)
				ui.Spacer(c)
				if a.PickMode {
					if ui.PrimaryButton(c, "Pick (F1)").Clicked() {
						a.PickMode = false
					}
				} else {
					if ui.Button(c, "Pick (F1)").Clicked() {
						a.PickMode = true
					}
				}
				if a.AssistantOpen {
					if ui.PrimaryButton(c, "Assistant (F2)").Clicked() {
						a.AssistantOpen = false
					}
				} else {
					if ui.Button(c, "Assistant (F2)").Clicked() {
						a.AssistantOpen = true
					}
				}
			})

		ui.Divider(c)

		// Main body + optional Assistant drawer
		ui.Row(c).Fill().Children(func() {
			ui.Column(c).Grow(1).FillHeight().Padding(16).Children(func() {
				switch a.ActiveTab {
				case 0:
					a.viewDataTab(c)
				case 1:
					a.viewTrainingTab(c)
				case 2:
					a.viewEvaluationTab(c)
				case 3:
					a.viewDrawTab(c)
				case 4:
					a.viewInsideTab(c)
				case 5:
					a.viewInfoTab(c)
				}
			})

			if a.AssistantOpen {
				a.viewAssistantPanel(c)
			}
		})
	})
}

func (a *App) pickable(c *ui.Context, topic string, fn func()) {
	if !a.PickMode {
		fn()
		return
	}
	t := c.Theme()
	picked := false
	el := ui.Column(c).
		FillWidth().
		Padding(4).
		Gap(4).
		Border(1, t.Accent).
		Radius(6).
		Cursor(ui.CursorHelp).
		Children(func() {
			if ui.Button(c, "Explain: "+topic).Clicked() {
				picked = true
			}
			fn()
		})
	if picked || el.Clicked() {
		a.PickedTopic = topic
		a.AssistantOpen = true
		a.PickMode = false
	}
}

func (a *App) viewPlaceholderTab(c *ui.Context, title, desc string) {
	t := c.Theme()
	ui.Column(c).Fill().Center().Gap(8).Children(func() {
		ui.Text(c, title).FontSize(22).Bold()
		ui.Text(c, desc).FontSize(14).TextColor(t.TextMuted)
	})
}
