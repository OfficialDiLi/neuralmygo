package assistant

import "testing"

func TestAdviseRules(t *testing.T) {
	// No photos -> prompt download.
	adv := Advise(AppState{})
	if len(adv) == 0 || adv[0].Title != "Download MNIST first" {
		t.Fatalf("expected download prompt, got %+v", adv)
	}

	// Exploded weights -> warn.
	adv = Advise(AppState{TrainCount: 1000, TestCount: 200, Exploded: true})
	if len(adv) == 0 || adv[0].Level != "warn" {
		t.Fatalf("expected explosion warning, got %+v", adv)
	}

	// Overfitting -> warn.
	adv = Advise(AppState{TrainCount: 1000, TestCount: 200, Epochs: 20, TrainAcc: 0.98, ValAcc: 0.80})
	if len(adv) == 0 || adv[0].Title != "Overfitting detected" {
		t.Fatalf("expected overfitting warning, got %+v", adv)
	}
}

func TestSearch(t *testing.T) {
	if len(Search("")) != len(Topics) {
		t.Fatalf("empty search should return all topics")
	}
	hits := Search("softmax")
	if len(hits) == 0 {
		t.Fatalf("expected softmax search hit")
	}
	if _, ok := Explain("learning rate"); !ok {
		t.Fatalf("expected Explain('learning rate') to succeed")
	}
}
