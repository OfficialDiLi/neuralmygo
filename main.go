package main

import (
	"fmt"
	"log"
	"os"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"neuralmygo/internal/cli"
	"neuralmygo/internal/project"
	"neuralmygo/internal/storage"
	appgui "neuralmygo/internal/ui"
)

func main() {
	paths := storage.DefaultPaths()
	if len(os.Args) > 1 {
		if err := cli.Run(os.Args[1:], paths); err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
		return
	}

	app := appgui.NewApp(paths)
	mygo.App.WhenReady(func() {
		w := mygo.NewWindow(mygo.WindowOptions{
			Title:     fmt.Sprintf("Neural network - digit recognition · v%s", project.Version),
			Width:     1440,
			Height:    900,
			MinWidth:  1280,
			MinHeight: 800,
			StateKey:  "main",
			Content:   ui.View(app.View),
		})
		app.SetWindow(w)
	})
	if err := mygo.App.Run(); err != nil {
		log.Fatal(err)
	}
}
