package assistant

import "strings"

// Search returns all knowledge topics matching query (case-insensitive).
// An empty query returns all topics.
func Search(query string) []Topic {
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		return Topics
	}
	var out []Topic
	for _, t := range Topics {
		if strings.Contains(strings.ToLower(t.Key), q) ||
			strings.Contains(strings.ToLower(t.Title), q) ||
			strings.Contains(strings.ToLower(t.Summary), q) {
			out = append(out, t)
		}
	}
	return out
}
