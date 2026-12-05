package assistant

// AppState is a UI-independent snapshot of the application for the Assistant rules engine.
type AppState struct {
	Tab             string
	TrainCount      int
	TestCount       int
	HasModel        bool
	TrainingRunning bool
	TrainingPaused  bool
	Exploded        bool
	Epochs          int
	TrainAcc        float64
	ValAcc          float64
	EvalAcc         float64
	LabChanged      bool
	LabOrigAcc      float64
	LabModAcc       float64
	DrawAnswer      int
	DrawConf        float64
}
