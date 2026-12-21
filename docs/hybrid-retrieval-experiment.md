# Hybrid retrieval experiment

Question: does adding BM25 keyword search to the vector search find more gold pages?
Setup: 100-report knowledge base, 92 single-company questions, 41 of them with gold pages.
BM25 and RRF are implemented in `src/deep_financial/bm25.py`.

## 1. First result: hybrid was worse

| Run | Hit@10 | MRR | Pool recall | Total (organizers' rules) |
|---|---|---|---|---|
| vector only | 0.81 | 0.69 | 0.81 | 116.28 / 138 |
| hybrid, RRF, raw question | 0.73 | 0.62 | 0.73 | 112.88 / 138 |

Only 3 of 41 questions changed, all from found to not found. The BM25 query was the full
question. It contains the company name, which is on almost every page of that company's own report,
and a template sentence ("If there is no mention, return False") shared by all questions. For
"Did Incitec Pivot Limited detail any restructuring plans ...", BM25 ranked the board letter, the
corporate directory and a legal notice first, because they repeat "Incitec Pivot Limited". Their
chunks pushed out vector candidates ranked 25 to 30, which included the gold page.

## 2. Retrieval-only comparison (no LLM, `scripts/hybrid_experiment.py`)

"Pool" is the set of pages that reaches the reranker. Hit@10 and MRR here are before reranking.

| Variant | Pool recall | Hit@10 | MRR | Pages in pool |
|---|---|---|---|---|
| A vector (baseline) | 0.829 | 0.561 | 0.336 | 24.5 |
| B RRF, raw question (first result) | 0.756 | 0.585 | 0.215 | 25.0 |
| C RRF, cleaned query | 0.829 | 0.634 | 0.426 | 24.4 |
| D union: vector 30 + BM25 top 5, raw | 0.829 | 0.561 | 0.336 | 26.3 |
| E union: vector 30 + BM25 top 5, cleaned | 0.829 | 0.561 | 0.336 | 27.5 |
| F union: vector 30 + BM25 top 10, cleaned | 0.854 | 0.561 | 0.336 | 29.9 |
| G BM25 only, cleaned | 0.707 | 0.561 | 0.416 | 19.4 |

The cleaned query drops the company names (from the routing list), the question template and common
words. Cleaning removes the loss (B to C) and improves the order before reranking. No variant adds
more than one question to the pool (F: 35 of 41 against 34 of 41), and F sends 5 more pages to the
paid reranking step.

## 3. End to end with variant C

| Run | Hit@10 | G | R | Total |
|---|---|---|---|---|
| vector only, run 1 | 0.81 | 74.0 | 84.55 | 116.28 |
| vector only, run 2 | 0.81 | 74.0 | 83.75 | 114.88 |
| hybrid C | 0.83 | 69.5 | 84.05 | 111.53 |

Wrong answers caused by retrieval: 7 (vector) and 4 (hybrid C). Wrong answers caused by generation:
11 and 12 (vector), 19 (hybrid C).

## Conclusion

- The first result was a query problem, not a flaw of BM25. A cleaned keyword query removes the loss.
- Retrieval improves by about one question (Hit@10 0.81 to 0.83). This is within what 41 questions can show.
- The final score did not improve: total 111.5 against 114.9 and 116.3. The two vector-only runs
  differ by 1.4 points, so run-to-run noise is real, but 4 to 5 points is larger than that. With two
  baseline runs and one hybrid run this is a weak signal, not a proven loss. I did not find out why
  generation errors rose when retrieval errors fell.
- Hybrid search stays off by default (`HYBRID_SEARCH=false`). The benchmark questions are
  template-based and mostly ask about concepts, so exact-term matching has little to add. It may
  matter more for questions with rare terms such as product names or figures.
