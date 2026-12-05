package assistant

// Topic is a searchable educational entry in the Assistant knowledge base.
type Topic struct {
	Key     string
	Title   string
	Summary string
}

// Topics contains concise explanations for all key concepts and UI controls.
var Topics = []Topic{
	{
		Key:     "learning rate",
		Title:   "Learning rate (lr)",
		Summary: "Controls how big each weight update step is. Too high causes loss to explode (NaN); too low makes training slow.",
	},
	{
		Key:     "cosine",
		Title:   "Cosine LR schedule",
		Summary: "Smoothly decays the learning rate from its initial value down to 0.001 over the planned epochs for finer convergence.",
	},
	{
		Key:     "momentum",
		Title:   "Momentum",
		Summary: "Accumulates a velocity vector across mini-batches (typically 0.9) to accelerate training and smooth noisy gradients.",
	},
	{
		Key:     "dropout",
		Title:   "Dropout",
		Summary: "Randomly zeroes a fraction of hidden neurons during each training step so the network cannot rely on single memorised paths.",
	},
	{
		Key:     "activation",
		Title:   "Activation functions",
		Summary: "ReLU and Leaky ReLU train fast with He init; Sigmoid and Tanh squash outputs smoothly with LeCun init.",
	},
	{
		Key:     "gradient norm",
		Title:   "Gradient norm",
		Summary: "Average weight correction magnitude per layer (||∇W|| / sqrt(size)). Near-zero values in early layers indicate vanishing gradients.",
	},
	{
		Key:     "confusion matrix",
		Title:   "Confusion matrix",
		Summary: "10×10 grid comparing true digits (rows) against predicted digits (columns). Off-diagonal cells highlight common confusions (e.g. 4 vs 9).",
	},
	{
		Key:     "pca",
		Title:   "2D point map (PCA)",
		Summary: "Projects penultimate-layer activations onto 2 principal components using SVD so similar digits cluster together.",
	},
	{
		Key:     "temperature",
		Title:   "Softmax temperature (T)",
		Summary: "Divides logits before softmax. T < 1 sharpens probabilities; T > 1 flattens them toward uniform uncertainty.",
	},
	{
		Key:     "pruning",
		Title:   "Weight pruning",
		Summary: "Zeroes out the smallest weights by magnitude in every layer. Most MLPs retain high accuracy even with 50–80% of weights pruned.",
	},
	{
		Key:     "softmax",
		Title:   "Softmax",
		Summary: "Turns 10 raw scores into positive probabilities summing to 100% via exp(z - max(z)) / Σ exp(z - max(z)).",
	},
	{
		Key:     "data augmentation",
		Title:   "Data augmentation",
		Summary: "Randomly rotates and shifts training digits each epoch so the network learns digit shape rather than exact pixel coordinates.",
	},
}

// Explain returns the topic matching key, or false if not found.
func Explain(key string) (Topic, bool) {
	for _, t := range Topics {
		if t.Key == key {
			return t, true
		}
	}
	return Topic{}, false
}
