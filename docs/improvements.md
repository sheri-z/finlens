# What could be improved

Section 1 is based on the run `full-100-final` (100 questions, gpt-4o-mini, total 118.4 of 150,
Ilya's submission 123.7), before the reranking change in section 2. Each point says what the data shows and what to try. None of the
proposed changes has been tried unless stated.

## 1. Where the answers go wrong

| | Questions | Right | Notes |
|---|---|---|---|
| Gold answer is N/A | 45 | 39 | 6 times we gave an answer where the gold says there is none |
| Gold answer exists | 55 | 37 | 8 times we said N/A for an answer that exists; 10 wrong values |

By type: boolean 18 of 24, name 8 of 9, number 47 of 58 (41 of those 58 have the gold answer N/A,
so only about 17 number questions test real extraction), **names (lists) 3.25 of 9**.

1. **The `names` type is the weakest, but the causes are mixed.** All 9 questions of this type but
   one ask the same thing: "which leadership positions changed at X in the reporting period".
   Looking at the 9 answers of `full-100-final`:
   - 2 right (Blue Apron, Kelly Partners).
   - 3 retrieval misses (Datalogic, Duni, Origin): no gold page in the top 10, so the answer model
     never saw the page that says who changed.
   - 2 answers where the gold is N/A and we listed positions (Crombie, Wheeler). The reports
     mention executives, but the gold says nothing changed.
   - 1 partial and 1 wording mismatch: Westwater's gold is "President and Chief Executive Officer",
     we returned three other positions; Origin's gold has 2 of the 3 positions we listed, so the
     overlap score is 0.25.
   The gold labels depend on what the organizers counted as a change, and the model lists every
   executive it sees. A prompt that asks for a position only when the report states an
   appointment, resignation or departure in the period could remove the 2 false positives, and
   a query that targets "appointed", "resigned", "departure" could fix some of the retrieval
   misses. Neither was tried, because nine questions are too few to tell a gain from the
   run-to-run noise.
2. **N/A is decided in both directions.** 6 false answers and 8 false N/A in 100 questions is the
   largest group of value errors. A second pass only for N/A decisions (is there any page that
   states this metric?) could be cheaper than changing the main prompt.
3. **Answer model.** Ilya's submission used o3-mini; this system uses gpt-4o-mini. G is 76 to 77
   against 81.8. A stronger answer model is the most direct thing to try. The rest of the
   pipeline (retrieval, reranking) can stay on the cheap model. The cost is about 13,000 tokens per
   question for the answer step, so a model that is 10 times more expensive adds roughly $0.02
   per question.

## 2. Cost and latency

Before: 51,600 tokens and 12.6 s per question, of which reranking took 38,500 tokens and 8.5 s.
Each reranking request held 2 pages (`RERANK_BATCH`), so the 25 pages of a typical question needed
12 calls that all repeat the long instruction.

**Done: batches of 4 pages.** `scripts/rerank_batch_experiment.py` ran retrieval only on the 41
questions with gold pages (2 runs each, 4 workers):

| Batch | Hit@1 | Hit@10 | MRR | Tokens per question | Seconds |
|---|---|---|---|---|---|
| 2 (before) | 0.585, 0.561 | 0.780, 0.780 | 0.675, 0.663 | 29,900 | 6.2-6.7 |
| 4 | 0.634, 0.683 | 0.805, 0.805 | 0.707, 0.736 | 25,500 | 5.7-6.4 |
| 6 | 0.683, 0.707 | 0.805, 0.805 | 0.728, 0.743 | 24,000 | 7.2-7.7 |
| 8 | 0.659 | 0.805 | 0.724 | 23,200 | 8.4 |
| 12 | 0.683 | 0.805 | 0.732 | 22,400 | 10.8 |

Larger batches rank better here (the model sees more candidates side by side) and cost less, but
they use fewer parallel calls, so time grows from batch 6 on. Batch 4 is the cheapest choice that
is not slower. End to end, three full runs of the 100 questions with batch 4: total 125.5, 123.9
and 123.3 (mean 124.2), against 118.4, 119.2 and 119.4 with batch 2. Tokens per question fell from
51,600 to 36,900 and the cost of the 100 questions from $0.90 to $0.64. The mean is now about
equal to Ilya's submission (123.7).

Not done: skip reranking when the best vector score is far ahead, or rerank only the top 15
pages; cache answers by question.

## 3. Retrieval

- Hit@10 is 0.81 on the 41 questions with gold pages; 8 of the 24 wrong answers have no gold page
  in the top 10, so retrieval is one third of the errors.
- Hybrid search did not help (see `docs/hybrid-retrieval-experiment.md`). Other options:
  search with a rewritten query (metric name plus synonyms), or add the page heading to each
  chunk before embedding.
- The chunk size (300/50) was never tuned. A test with 200 and 500 tokens would need a new index
  for the 5-report set (about $0.01 each).

## 4. Numbers and units

- Fixed this round: a unit given only in a table heading was missed. Two changes now handle it
  (`unit_hints`, `reconcile_units`).
- Still open: a figure quoted in the text without a unit nearby, and reports with two currencies.
- **Comparison questions were not stable, now fixed.** Duni Group reports in SEK and the question
  asks for EUR. The model sometimes answered N/A (correct) and sometimes returned a number (1 wrong
  in 3 runs). A company whose report currency differs from the question currency is now dropped
  before any model call, using the currency from the tagging step. The 8 comparison questions, 3 runs
  each: 24 of 24 right. Companies that report in USD or SEK are no longer queried, so each
  comparison also costs less. The risk is a wrongly extracted currency: NuCana (a GBP reporter) was
  extracted as USD, which is harmless here because both differ from EUR, but a EUR reporter
  extracted as another currency would be dropped.
  On the deployed service the first comparison question went from 200,431 tokens, $0.035 and 17.5 s
  to 30,474 tokens, $0.0055 and 11.5 s.

## 5. Measuring

- A single run varies by about 1.4 points in total score (two runs of the same code). Most of the
  comparisons in this project were one run each, so a difference under about 3 points should not
  be trusted. Use `evaluate --repeat 3` for decisions.
- The same code does not score the same on different days. Three runs of one version on one day gave 123.3 to
  125.5; the old and the new code, run one after the other three days later, gave 122.0 (old) and 119.2 and
  118.3 (new). The retrieval metrics were the same in all of them. When a comparison matters, run both versions
  on the same day, three times each, and keep the run files.
- Only 41 of the 100 questions have gold pages, and 45 have the answer N/A, which makes the
  benchmark easier to pass than real use. A small set of answerable questions written by hand
  would show more.
- RAGAS: Faithfulness 0.74 and Answer Relevancy 0.75 on 45 answers. The responses are a short
  summary plus a number, so these metrics have little to judge. The citation check
  (`evaluation/grounding.py`) did not separate right from wrong answers either.

## 6. Parsing

- Three reports needed OCR. The text is readable, but MongoDB lost letters in ordinary words, and
  nobody has checked the table numbers after OCR. Compare a few balance sheet values with the PDF.
- Docling runs at 0.87 s per page without OCR and 4 to 5 s with OCR. For a larger collection,
  parse on a machine with a GPU or in parallel processes.

## 7. Running it in the cloud

- The rate limit and the daily cap are in memory, per instance. Moving them to a small store (for
  example Firestore) would keep them across restarts and allow more than one instance.
- The knowledge base is inside the image, so a new report means a new image. Storing the indexes in
  Cloud Storage and loading them at start would make `update` + `/reload` work in the cloud too.
- There is no alert on errors or on cost beyond the budget emails. Cloud Run's error rate and the
  request log could feed an alert.
- An expired OpenAI key broke the service once, and a used-up credit balance did the same. An
  alert on 401 and 429 responses from OpenAI would have shown both sooner.

## 8. Order I would work in

1. `names` questions: 5.75 points are lost there, but only with a better query for "appointed / resigned" and a stricter prompt, and the 9 questions are too few to measure a gain.
2. ~~Larger rerank batches~~ done (batch 4).
3. Stronger answer model, measured with `--repeat 3`.
4. N/A second pass.
