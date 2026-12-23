# FinLens
A question-answering system over company annual reports (PDF), following the approach in
[Ilya Rice: How I Won the Enterprise RAG Challenge](https://abdullin.com/ilya/how-to-build-best-rag/).
The knowledge base is the 100 annual reports of round 2 of the
[Enterprise RAG Challenge](https://github.com/trustbit/enterprise-rag-challenge) (14,454 pages),
scored against the organizers' manually proofread gold answers. The winner's answers from
[IlyaRice/RAG-Challenge-2](https://github.com/IlyaRice/RAG-Challenge-2) (MIT) serve as a second reference.
Pipeline: Docling parsing (OCR for broken text layers) -> cleaning -> LLM tagging -> 300-token chunks in
one Milvus collection per company -> company routing by regular expression -> vector search -> LLM reranking ->
answer by type with page references; comparison questions are split per company. Served by FastAPI, with a
LangGraph workflow and a web-search fallback over MCP. It runs on Google Cloud Run.

**Current result** (all 100 questions, gpt-4o-mini, mean of 3 runs): total score 124.2 of 150, the winner's
submission scores 123.7. 37,000 tokens, about $0.0064 and 11 s per question. Details in
[Results](#results), what to improve in [docs/improvements.md](docs/improvements.md).

Documents: [parsing and chunking](docs/parsing-and-chunking.md),
[hybrid retrieval experiment](docs/hybrid-retrieval-experiment.md), [deployment](docs/deployment.md),
[what could be improved](docs/improvements.md), [temporary public link](docs/public-link.md).

## Roadmap
- [x] Project skeleton, download of the dataset with gold answers
- [x] Parsing (Docling, page numbers and tables kept), OCR for broken text layers, cleaning
- [x] Tagging: LLM-extracted metadata, company routing list
- [x] Ingestion: 300-token chunks (50 overlap), one Milvus collection per company (Milvus Lite)
- [x] Retrieval: company routing -> vector search -> parent page -> LLM reranking (4 pages per request)
- [x] Answering by type with structured output and page references; unit hints and unit reconciliation
- [x] Questions that compare several companies (split per company, currency pre-filter)
- [x] Evaluation: organizers' scoring, Hit@k / MRR, RAGAS, `evaluation.py` export, tokens and latency
- [x] LangGraph workflow, web search fallback via MCP
- [x] FastAPI service, Postman collection (Newman: 16 requests, 56 assertions), request log
- [x] Build command with per-stage timing, resumable stages, 100-report data set
- [x] Hybrid retrieval (BM25 + RRF): built and measured, off by default
- [x] Update one report without a rebuild (`update`, `/reload`)
- [x] Docker image and deployment to Google Cloud Run with a monthly spend cap
- [ ] Dify version for comparison
## Round 2: requirements and status

| # | Requirement | Status |
|---|---|---|
| 1 | FastAPI for the RAG, tested with Postman | Done: 16 requests, 56 assertions (run with Newman against the current code; includes usage, `/reload` and a comparison question) |
| 2 | Present the PDF parsing method and chunking | Done: [docs/parsing-and-chunking.md](docs/parsing-and-chunking.md) (Docling, OCR for broken text layers, cleaning, 300/50 chunks, numbers from the 100 reports). The chunk size was not tuned |
| 3 | Strict prompt with citations | Done, with limits: cited pages must have been retrieved, and `finlens.evaluation.grounding` checks that the answer appears on a cited page. The check does not separate right from wrong answers, see Results |
| 4 | Structured output (Pydantic) | Done |
| 5 | Hybrid retrieval | Done, off by default (`HYBRID_SEARCH=true` or `--hybrid`): BM25 + vector merged with RRF. It did not improve the score, see [docs/hybrid-retrieval-experiment.md](docs/hybrid-retrieval-experiment.md) |
| 6 | Evaluation | Done, see below. What to improve: [docs/improvements.md](docs/improvements.md) |
| 7 | Logging | Done: JSON lines with levels and a request id, successes logged too, chunk ids for tracing back to the text. See [Logging](#logging) |
| 8 | Deployment (cloud) | Done: Google Cloud Run (service `finlens`, vectors in Zilliz Cloud, files in a Cloud Storage bucket, `POST /reports` runs the Cloud Run Job `finlens-update` with Docling, `/ready` checks the vector database), built from the `Dockerfile` by Cloud Build, keys in Secret Manager, $10 monthly spend cap, `X-API-Key` required. See [docs/deployment.md](docs/deployment.md) |
| 9 | How to update information | Done: `finlens.pipeline.update add/remove` changes one report in about 1.5 minutes, `POST /reload` (or `?parse=true`, which also parses new reports in the background) makes a running API use it. See [Updating the knowledge base](#updating-the-knowledge-base) |

Evaluation, in detail:

| Item | Status |
|---|---|
| RAGAS or several metrics | Done: Hit@k, MRR, answer and reference scores, RAGAS Faithfulness. Answer Relevancy added, see below |
| Time to build the knowledge base | Measured per stage by `finlens.pipeline.build` (`build_report.json`); done, see the results below |
| Inference latency | Done: per stage in `usage.latency_seconds`; `evaluate` reports p50 and p95 per request (4 requests run at once, so these are higher than for a single request) |
| Token consumption per request | Done: `usage` in the `/ask` response and in every `evaluate` run (tokens by stage, cost) |
| Compare with the golden dataset using `evaluation.py` | Done: `uv run python -m finlens.evaluation.export --run NAME --gt <ground truth file>` writes `answers.json` and scores it with `evaluation.py` (47 of 100 fully correct) |

Note on the golden file that comes with `evaluation.py`: its `submission_name` is "Ilia Ris v.4", and all
100 answers and page lists are identical to the competition winner's submission, so it is a system output,
not a human-checked answer key. Against the organizers' manually proofread answers it scores G 82/100,
R 83.8/100, total 123.73/150. Scoring a system against it measures similarity to that submission, so results
are also reported against the organizers' answers.

### Results
All 100 questions, gpt-4o-mini, three full runs after the last change (`RERANK_BATCH` 4):

| Measure | Ours | Ilya's submission |
|---|---|---|
| Total (organizers' rules) | **124.2 / 150** (125.5, 123.9, 123.3) | 123.73 / 150 |
| `evaluation.py`, fully correct | 47 of 100 | n/a |
| Hit@1 / Hit@10 / MRR (41 questions with gold pages) | 0.65 / 0.81 / 0.72 | n/a |
| Tokens, cost, latency per question | 36,900, $0.0064, p50 11.4 s / p95 14.5 s | n/a |

How the score got there (one run each unless noted; the same code scores about 1.4 points apart
from run to run):

| Change | Total / 150 |
|---|---|
| First run on all 100 questions (comparison questions added) | 119.2 |
| Example for numbers in millions in the number prompt | 119.4 |
| Unit hints and unit reconciliation | 118.4 |
| 4 pages per reranking request, currency pre-filter for comparisons (3 runs) | 123.3 to 125.5 |
| Hybrid search switched on (92 questions, 112.9 of 138 against 116.3), not kept | lower |

**Comparison questions** (8 of the 100, five companies each, `finlens.service.comparison`): the question is split
by a regular expression into one question per company, each is answered from its own report in
parallel, and the lowest or highest number is picked in Python. A company is left out when its report
is in another currency than the question asks for, or when its answer is N/A. 24 of 24 right in 3 runs.
They get 0 for references, because the gold pages are spread over all five reports.

**Unit errors.** A table heading often states "in millions" far from the figure, and the model read
`Total assets | 59,245` as thousands even though its own reasoning said "EUR 59,245 million". Two
changes in `service/answering.py` fix it: `unit_hints` lists phrases such as "($ in millions)" at the top of a
page, and `reconcile_units` corrects a final number whose digits match an amount the model quoted
with a unit but whose scale differs. On 12 companies that report in millions (3 questions each,
`scripts/unit_experiment.py`) the number of answers that disagreed with the model's own quote fell
from 11 to 0. That test and the fix use the same quote, so it shows consistency, not independent
correctness; the values do match the real figures. The benchmark score did not move because of it.

**RAGAS** (45 answers; N/A and comparison answers skipped): Faithfulness 0.74, Answer Relevancy 0.75.
Faithfulness separates right from wrong answers a little (0.78 against 0.67), relevancy hardly at all.
**Citation check** (`python -m finlens.evaluation.grounding --run NAME`, no LLM): a number or name must appear on
a cited page. Only 26 of 100 answers can be checked, and the check does not tell right from wrong, so it
is a debugging aid, not a filter.

**Knowledge base build** (14,454 pages, 58,758 chunks): parse 12,503 s (Docling, CPU), clean 2,188 s,
tag 145 s, ingest 716 s (12.0 M embedding tokens, $0.24). A bug found on the way: the tagger returned
"Annual Report" as the name of the MongoDB report, so 74 of 92 questions matched two companies; generic
headings are now dropped from the routing names.

**After the move from FAISS to Milvus Lite** (same vectors, copied without new embeddings): 499 of 500 test
searches returned the same top 30 chunks (the other one differed by a near tie, largest score difference 2.4e-7),
and the retrieval metrics of the full run match (Hit@1 0.61 to 0.66, Hit@10 0.81, MRR 0.69 to 0.71). The total
total score on the same questions: 119.2 and 118.3 with the Milvus code, and 122.0 with the old FAISS
code run the same day. Runs of the old code three days earlier gave 123.3 to 125.5, so scores drifted down over
those days. The gap between old and new code on the same day (about 3 points) is a little more than the usual
run-to-run spread (1.4 to 2). I could not find out whether it comes from the answer model changing under the
same name or from the code changes. The top 10 pages of a question are the same in only 38 to 43 of 100
questions between any two runs, old or new, so the reranking is the noisy part. Further runs for this
comparison stopped when the OpenAI spend limit was reached.

Table serialization is left out on purpose: the original author found it slightly hurt results.
## Code structure
```
src/finlens/
  schema.py        every Pydantic class: LLM outputs, API input, API output
  prompts.py       prompt texts only
  config.py        settings from .env and environment variables
  paths.py         where the data lives (RAG_DATA_DIR)
  main.py          the FastAPI app: wires the routers, startup checks, error handler, the web page
  static/          index.html, the web page at /
  router/          HTTP only: parse the request, call a service, shape the response
    ask.py         POST /ask
    system.py      GET /health, GET /ready, GET /companies, POST /reload, GET /reload/status
    reports.py     POST /reports (upload a report), DELETE /reports/{sha1}
    deps.py        API key check and request limits
  service/         the logic of answering a question
    routing.py     which company a question is about (regular expressions)
    retrieval.py   vector search, page expansion, LLM reranking
    vector_store.py   the Milvus collections: store a report, search, read vectors back
    embedding.py   text to vectors with the embedding model
    answering.py   answer by type, check the cited pages, unit correction
    comparison.py  questions that compare several companies
    knowledge_base.py   reload the knowledge base, update it in the background
    workflow.py    the LangGraph graph that connects the steps
    bm25.py        keyword search for the optional hybrid mode
    web_search_server.py   the MCP server for web search
  model/domain.py  data objects passed between services (Answer, RetrievedPage, Company)
  core/            telemetry (tokens, cost, latency) and the request log
  pipeline/        building and updating the knowledge base (download, parse, clean, tag, ingest, build, update)
  evaluation/      scoring (evaluate, export, ragas_eval, grounding)
```
Rules: a router never contains logic, a service never knows about HTTP, classes that describe
data in or out are in `schema.py`, and functions that start with `_` are private to their module.
Every module with a command line runs as `uv run python -m finlens.<package>.<module>`.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your OPENAI_API_KEY
```

Run the unit tests (no API calls, no data needed) and the linter:

```bash
uv run pytest
uvx ruff check src tests
```

## Data

```bash
uv run python -m finlens.pipeline.download
```

Downloads into `data/erc2/` (git-ignored). Each source is pinned to a fixed commit, and each PDF
is named by its SHA-1 and verified after download.

All 100 competition reports can be built into a separate data directory, so the 5-report system keeps
working. `RAG_DATA_DIR` sets the data directory (relative paths start at the project root):

```bash
RAG_DATA_DIR=data/erc2_full uv run python -m finlens.pipeline.download --all --pdf-source pdfs
```
`--pdf-source` copies (and verifies) PDFs you already have instead of downloading them. This gives 92
single-company questions and 8 comparison questions that name five companies each (100 in total).

The 5 companies have the most single-company questions among the 100 competition reports.
6 of the 17 gold answers are N/A, which tests whether the system makes up answers.
The 8 multi-company comparison questions are not part of this 5-report set: none of them involve only these 5 companies.

| Company | Pages | Questions |
|---|---|---|
| AA Limited | 62 | 4 |
| HCA Healthcare, Inc. | 133 | 4 |
| Wheeler Real Estate Investment Trust, Inc. | 93 | 3 |
| Ritchie Bros. Auctioneers Incorporated | 144 | 3 |
| Albany International Corp. | 131 | 3 |

| File | Content |
|---|---|
| `pdf_reports/*.pdf` | 5 annual reports, 563 pages in total |
| `subset.csv` | Organizer metadata and tags (LLM-extracted by the organizers, used to generate questions) |
| `questions.json` | 17 questions with gold answers and gold page references (converted to 1-based) |
| `answers_ilya.json` | The winning system's answers to the same questions |

## Build the knowledge base

```bash
uv run python -m finlens.pipeline.build                                   # the 5 reports
RAG_DATA_DIR=data/erc2_full uv run python -m finlens.pipeline.build --all --pdf-source pdfs   # all 100
```
Runs download, parse, clean, tag and ingest, each as its own process (parsing is the heavy stage and
uses torch), and times every stage. `build.log` in the data directory has everything the stages
printed (follow a long run with `tail -f`), and `build_report.json` has seconds per stage, pages,
chunks, embedding tokens and the cost estimate. A failing stage stops the build; running the same
command again continues, because parsing skips what is done.

## Parsing

```bash
uv run python -m finlens.pipeline.parse            # all reports, or pass sha1 prefixes
```

Uses [Docling](https://github.com/docling-project/docling) with table structure on and OCR off
(OCR is only needed for documents with a broken text layer). Output in `data/erc2/`:

- `parsed/<sha1>.docling.json`: full Docling document, so later steps can re-export without re-parsing
- `pages/<sha1>.json`: Markdown per page, 1-based page numbers

On an Apple M4 it takes about 1 s per page (about 10 minutes for all 563 pages).
The first run also downloads Docling's layout and table models.

Parsing can be stopped and started again: reports that are already parsed are skipped
(`--force` parses them again), a report that fails is reported and skipped while the others still run
(exit code 1 at the end), and files are written to a temporary name and renamed, so an interrupted run
leaves nothing half-written.

## Cleaning

```bash
uv run python -m finlens.pipeline.clean
```

Re-exports each page from the saved Docling JSON (no re-parsing) into `pages_clean/<sha1>.json`.

- Docling export options do most of the work: compact tables (the column padding was 18-32% of
  all characters), no HTML/underscore escaping, no image placeholders.
- A few regexes remove symbol-font leftovers (control codes, private-use glyphs, the replacement
  character: 33 of 2.1 million characters), table-of-contents dot leaders and extra whitespace.
- A quality check flags documents with a broken text layer (glyph codes, garbled words) so they can be
  re-parsed with `--ocr`, which also replaces a page's broken text layer with full-page OCR
  (Docling's `replace_broken_text_layer`). None of the 5 reports needed it, so this path was checked
  only on pages with a good text layer (unchanged) and on a picture-only page (read by OCR), not on a
  real PDF with a broken text layer.
- Page headers and footers need no extra handling: Docling already excludes them from the body.

| Report | Before | After | Smaller |
|---|---|---|---|
| AA Limited | 521,073 | 383,243 | 26% |
| HCA Healthcare | 669,508 | 547,248 | 18% |
| Wheeler REIT | 442,499 | 298,808 | 32% |
| Ritchie Bros. | 659,037 | 492,093 | 25% |
| Albany International | 540,368 | 389,245 | 28% |

## Tagging

```bash
uv run python -m finlens.pipeline.tag
```

Extracts document metadata with `gpt-4o-mini` structured output and writes `data/erc2/metadata.json`.

- Input: the first pages of each report (up to 15k characters), plus the 3 most frequent
  "year ended <date>" phrases from the whole report. The first pages often name only the report year:
  AA's "Annual Report 2021" covers the year ended 31 January 2022.
- Fields: legal name, aliases and tickers, currency, industry (the organizers' list), period end.
- Routing list: the organizer name plus the extracted names and aliases, mapped to the report's sha1.
  It is used later to route a question to the right company index.

Compared with the organizer metadata (`subset.csv`, also LLM-extracted):

| Field | Match |
|---|---|
| Company name (ignoring legal suffixes like "Inc.") | 5/5 |
| Currency | 5/5 |
| Industry | 4-5/5 |
| Period end | 5/5 (checked by hand) |

Industry is the one unstable field. Albany International makes paper machine fabrics and aerospace
composites, so runs alternate between "Aerospace & Defense" (the organizers' label) and "Technology".
It is not used for routing.

Short aliases such as "AA" can appear inside other words, so routing must match whole words and
prefer the longest name.

## Ingestion

```bash
uv run python -m finlens.pipeline.ingest
```

Writes the vectors to Milvus (`milvus.db` in the data directory, one collection `report_<sha1>` per report, row id = chunk id) and the text to `indexes/<sha1>.chunks.json` (chunk id, page number, text).

- Chunks never cross page boundaries and record their page number, so a hit can be expanded
  to its full parent page during retrieval.
- 300-token chunks with 50-token overlap, split by LangChain's `RecursiveCharacterTextSplitter`
  on Markdown structure (headings, paragraphs, lines), measured with the `cl100k_base` tokenizer.
- `text-embedding-3-small`, one Milvus collection per company with a flat index and the inner product
  metric: exact search, and inner product equals cosine similarity because OpenAI embeddings are unit length.

| Report | Pages | Chunks |
|---|---|---|
| AA Limited | 61 | 405 |
| HCA Healthcare | 132 | 566 |
| Wheeler REIT | 92 | 381 |
| Ritchie Bros. | 143 | 541 |
| Albany International | 130 | 474 |

2,367 chunks and 491,563 tokens in total, about $0.01 to embed.

Quick check with plain vector search: for 7 of the 8 questions with gold pages, a gold page is among
the pages of the top-5 chunks. The miss is Albany's "R&D spending on advanced programs".

## Retrieval

```bash
uv run python -m finlens.service.routing   "Did AA Limited announce any new product launches?"
uv run python -m finlens.service.retrieval "Did AA Limited announce any new product launches?"
uv run python -m finlens.service.retrieval --no-rerank "..."
```

1. **Company routing** (`service/routing.py`): whole-word match against the routing list, longest name first.
   Tickers of 4 characters or less match case-sensitively, so "AA" or "AIN" in ordinary words are ignored.
   No LLM needed: 17/17 questions route correctly.
2. **Vector search**: top 30 chunks in that company's index.
3. **Parent pages**: chunks are mapped to their full pages, deduplicated, keeping the best chunk score.
4. **LLM reranking**: `gpt-4o-mini` scores pages 2 at a time from 0 to 1, with the original prompt
   (`prompts.py`). Combined score = 0.7 × LLM score + 0.3 × vector score. Top 10 pages are returned.

One change from the original schema: each ranking also returns its block number. Scores used to be
matched to pages by list position, and the model sometimes returned them out of order. In one batch
the AA cash flow statement (page 37) got the score meant for the other page, 0.2 instead of 0.9.

Rank of the first gold page, on the 8 questions that have gold pages:

| | Gold page at #1 | In top 3 | In top 10 |
|---|---|---|---|
| Vector search only | 4/8 | 6/8 | 7/8 |
| With LLM reranking | 7/8 | 7/8 | 7/8 |

The miss is Albany's "R&D spending on advanced programs": the report says "Company-funded research
expenses totaled $31.4 million". The wording differs so much that the page ranks 32nd in vector search,
outside the 30-chunk sample, so reranking never sees it.

## Answering

```bash
uv run python -m finlens.service.answering --kind number "What was the Dividend per share (in USD) for Ritchie Bros. Auctioneers Incorporated?"
```

- One system prompt, example and schema per answer type (`name`, `number`, `boolean`, `names`), taken from
  the original project (`prompts.py`). The number prompt carries most of the rules: exact metric match only,
  no calculations, N/A on currency mismatch, scale by thousands or millions, parentheses mean negative.
- Structured output with chain of thought: the schema field order makes the model write a step-by-step
  analysis, then a summary, then the pages it used, then the final answer.
- Cited pages that were not among the retrieved pages are dropped.
- Answer model: `gpt-4o-mini` by default (`ANSWER_MODEL` in `.env`). The original won with `o3-mini`.

Two changes from the original:

- The boolean answer description said "if ... in context there is information about it, return False",
  the opposite of what was meant. Fixed to "if the context has no information about it, return False".
- The original padded page references to at least 2 pages, a scoring tactic for the competition.
  Left out here.

First run on all 17 questions: 12 match the gold answer, the winner's system gets 13. The only question
where the two systems differ is AA's new product launches: `gpt-4o-mini` reads new EV services as launches
(gold: False). Proper scoring follows in the evaluation step.

## Evaluation

```bash
uv run python -m finlens.evaluation.evaluate --name baseline
```

Answers all 17 questions and scores them with the organizers' rules (`rank.py`), next to the winner's answers.
Each run is saved to `data/erc2/runs/<name>.json` with the settings used.

- G, answer score: numbers within 1%, booleans and names by equality, name lists by Jaccard overlap, N/A only matches N/A.
- R, reference score: starts at 1, -0.1 per cited page that is not a gold page, -0.25 per gold page group missed.
- Total = G + R / 2, at most 1.5 per question. The organizers' leaderboard lists G and R separately too.
- Retrieval, on its own: Hit@1, Hit@10, MRR and gold page group recall of the 10 pages given to the
  answer model, for the 8 questions with gold pages. Computed from the gold pages, no LLM involved.
- Error source: each wrong answer counts as a retrieval error (no gold page retrieved) or a
  generation error (gold page retrieved, or no gold page exists, and the answer is still wrong).

```bash
uv run python -m finlens.evaluation.evaluate --name gpt-4o-mini --repeat 3   # mean, min, max over 3 runs
```

Answers change between runs even at temperature 0, so one run is not enough to compare settings.
Retrieval is nearly identical across runs; the changes come from borderline questions in answering,
for example whether removing cumulative dividend rights on preferred stock counts as a change
to Wheeler's capital structure.

| Run | Value | Reference | Total |
|---|---|---|---|
| Winner (`o3-mini`), its competition answers | 13/17 | 15.25/17 | 20.62/25.5 |
| `gpt-4o-mini`, mean of 3 runs | 12.67/17 (12-13) | 15.25/17 | 20.30/25.5 (19.73-20.68) |

Before N/A answers stopped citing pages, the reference score was 14.05 in a single run.

Retrieval and error sources for the same 3 runs:

| Hit@1 | Hit@10 | MRR | Gold group recall | Wrong answers |
|---|---|---|---|---|
| 0.875 | 0.875 | 0.875 | 0.875 | 1 retrieval (Albany R&D), 3-4 generation |

Most errors come from generation, so prompt and model changes are the place to start, not retrieval.

### Faithfulness (RAGAS)

```bash
uv run python -m finlens.evaluation.ragas_eval --run gpt-4o-mini-1   # default: latest run
```

The scores above say whether an answer matches the gold answer, not whether the explanation behind it
is backed by the report. [RAGAS](https://docs.ragas.io/) Faithfulness checks that: an evaluator LLM
(`gpt-4o-mini`) splits the response (reasoning summary + final answer) into claims and checks each
claim against the retrieved pages. Score = supported claims / all claims.

- It reads a saved run, so the pipeline is not run again. Cost: about $0.02 per run.
- Only this RAGAS metric is used. Answer correctness and retrieval already have gold labels and are
  scored exactly without an LLM judge; Faithfulness is the one thing rules cannot check.
- N/A answers are skipped: they make no claim about the report.
- RAGAS usage analytics are turned off (`RAGAS_DO_NOT_TRACK`).

Run `gpt-4o-mini-1`: mean 0.79, 4 of 9 answers fully supported.

- The numeric answers (cash flows, dividend per share) score 1.0.
- Answers of the form "the report does not mention X" score lowest (0.4-0.5): a claim about something
  being absent cannot be entailed by any page, so it counts as unsupported.
- The wrong Wheeler answer (CEO and President changed, but in 2021, before the reporting period)
  scores 1.0: every claim is in the report. Faithfulness measures grounding, not correctness, so it
  complements the gold-answer score rather than replacing it.

## Web search MCP server

```bash
uv run python -m finlens.service.web_search_server          # MCP over stdio
uv run mcp dev src/finlens/mcp_server.py     # try it in the MCP Inspector
```

`service/web_search_server.py` is a small MCP server written with the official Python SDK (`FastMCP`, `mcp` 1.x).
It exposes one tool, `web_search(query, max_results=5)`, returning title, URL and snippet per result.

- Search backend: DuckDuckGo through `ddgs`, no API key needed. Only `search()` depends on it.
  `ddgs` sometimes finds nothing for an ordinary query, so `search()` retries 3 times and then
  returns an empty list instead of a tool error. For steadier results, swap in a paid API such as Tavily.
- Transport: stdio. The client starts the server as a subprocess, so the server never prints to stdout.
- `mcp` is pinned below 2.0: version 2 renamed `FastMCP` and changed the client API, and
  `langchain-mcp-adapters` (used by the LangGraph workflow) requires `mcp<2`.

To use it from other MCP clients (Kiro, Claude Desktop), register the command
`uv --directory <path-to-finlens> run python -m finlens.service.web_search_server`.

## Workflow (LangGraph)

```bash
uv run python -m finlens.service.workflow --kind number "What was the Dividend per share (in USD) for Ritchie Bros. Auctioneers Incorporated?"
uv run python -m finlens.service.workflow "What was Apple's total revenue in fiscal 2022 in USD?"   # kind detected
uv run python -m finlens.service.workflow --mermaid
```

```mermaid
graph TD;
  START([start]) --> classify
  classify --> route
  route -.->|known company| retrieve
  route -.->|no known company, or several| web_search
  retrieve -.->|best page relevance >= 0.3| answer_from_kb
  retrieve -.->|best page relevance < 0.3| web_search
  web_search --> answer_from_web
  answer_from_kb --> END([end])
  answer_from_web --> END
```

- `classify` asks the LLM for the answer type (number, boolean, name, names) when none is given,
  so free-form questions work. It is skipped when `--kind` is passed.
- `web_search` calls our MCP server through `langchain-mcp-adapters`, which starts it as a subprocess
  over stdio, the same way any MCP client would.
- `answer_from_web` uses the same answer types and `final_answer` rules as the knowledge base prompts,
  with numbered search results as context, and returns the URLs it used.
- An N/A answer from the knowledge base does not trigger a web search. For many questions N/A is the
  correct answer ("the report does not state this"), and a number from the web would be scored wrong.
- The relevance threshold is low on purpose. On the 17 test questions the best page always scores at
  least 0.4, including questions about metrics the report does not contain (gold N/A) and questions
  whose answer is on the page under different wording. Reranking scores cannot tell "the report lacks
  this" from "the report says it differently", so in practice the fallback fires on routing.
- The evaluation still uses the knowledge base only (`answer.answer`), as in the competition.

## HTTP API (FastAPI)

```bash
uv run python -m finlens.main          # http://127.0.0.1:8000/docs
API_PORT=8001 uv run python -m finlens.main   # if port 8000 is taken (then use it as base_url in Postman)
```

| Method | Path | Key | Description |
|---|---|---|---|
| GET | `/health` | no | Liveness check |
| GET | `/companies` | yes | Companies in the knowledge base |
| POST | `/ask` | yes | `{"question": "...", "kind": null}` -> answer, source, page references or URLs, workflow trace, `request_id`, `usage` (tokens by stage, cost, latency by stage) |
| POST | `/reload` | yes | Load the knowledge base from disk again. With `?parse=true`: parse, clean, tag and index the reports that are new or changed on disk in the background, then reload (returns 202) |
| POST | `/reports` | yes | Upload a PDF (form fields `file`, `name`, `currency`, `industry`, optional `replaces`): it is stored, listed and indexed in the background (202). 501 where Docling is not installed |
| DELETE | `/reports/{sha1}` | yes | Remove a report and its vectors |
| GET | `/reload/status` | yes | State of that background update: `idle`, `running`, `done` or `failed`, the stage, the error |
| GET | `/docs` | no | Swagger UI to try the endpoints in the browser |
| GET | `/` | no | A web page: ask a question (answer, sources, cost) and add a report. The visitor types the API key, which stays in the browser (`src/finlens/static/index.html`, no build step) |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What was the Dividend per share (in USD) for Ritchie Bros. Auctioneers Incorporated?"}'
```

Every `/ask` call costs OpenAI credits (about $0.005-0.01), so access is limited by default:

- `API_KEY` must be set in `.env`, or the server refuses to start. Clients send it as `X-API-Key`.
- At most 10 requests per minute per client IP and 200 per day in total (`RATE_LIMIT_PER_MINUTE`,
  `DAILY_REQUEST_LIMIT`). Counters live in memory and reset when the server restarts.
- Unexpected errors return `{"detail": "internal error"}`; details go to the server log only.
- The server listens on 127.0.0.1 only (`API_HOST`). Public access goes through a tunnel, or through Cloud Run
  (see [docs/deployment.md](docs/deployment.md)), where the container listens on 0.0.0.0 and the per-IP
  limit uses the address of the connection.
- Also set a monthly usage limit for the OpenAI key in the OpenAI dashboard.

## Logging
Every line is one JSON object: `time`, `level`, `logger`, `event`, and the `request_id` of the request it belongs to,
plus fields that depend on the event. Lines go to standard output (Cloud Run collects them) and, with `LOG_FILE`
set, to a rotating file. `LOG_LEVEL` (default `INFO`) sets the threshold. The question text is not logged unless
`LOG_QUESTIONS=true`, and no secret is ever a field.

| Level | Meaning | Events |
|---|---|---|
| DEBUG | detail for finding a bug | `retrieve.candidates` (every candidate page and its chunk ids), `rerank.batch` |
| INFO | a step succeeded | `startup.ok`, `classify.ok`, `route.ok`, `retrieve.ok`, `answer.ok`, `compare.ok`, `web_search.ok`, `reload.ok`, `ask.ok` |
| WARNING | a problem, but the request still gets an answer | `route.fallback`, `retrieve.low_relevance`, `web_search.empty`, `answer.dropped_pages`, `answer.unit_corrected`, `auth.rejected`, `rate_limit.rejected` |
| ERROR | one request failed | `ask.error` (with the traceback), `ask.timeout` |
| CRITICAL | the service cannot work until someone acts | `startup.failed` (no API key, no knowledge base), `openai.unusable` (key refused, expired or no credit) |

**Tracing an answer back to the text.** The `ask.ok` line has `evidence`: every page the model saw, the ids of the
chunks that found it, the vector score, the LLM score and whether the answer cited it. A chunk id is the position of
the chunk in `indexes/<sha1>.chunks.json`. To follow a request:
```bash
uv run python -m finlens.evaluation.trace REQUEST_ID --log logs/requests.jsonl
```
It prints the lines of the request and the text of the chunks behind the cited pages (`--all` for the others). The
`request_id` is also in the response of `/ask`.

## Updating the knowledge base
A report is identified by the SHA1 of its PDF. Every stage skips a report whose outputs are newer than its inputs, so a change only touches that report:
```bash
# a new company
uv run python -m finlens.pipeline.update add report.pdf --name "Acme Corp." --currency USD --industry Technology
# a newer report of a company already in the knowledge base (removes the old one)
uv run python -m finlens.pipeline.update add new.pdf --name "Acme Corp." --currency USD --industry Technology --replaces 0279901b
# a report that is no longer wanted
uv run python -m finlens.pipeline.update remove 0279901b
curl -X POST http://127.0.0.1:8000/reload -H "X-API-Key: $API_KEY"     # a running API loads the change
```
The API can also do the parsing. Register the report on disk, then let the running service process it:
```bash
uv run python -m finlens.pipeline.update add report.pdf --name "Acme Corp." --currency USD --industry Technology --no-refresh
curl -X POST "http://127.0.0.1:8000/reload?parse=true" -H "X-API-Key: $API_KEY"   # 202, runs in the background
curl http://127.0.0.1:8000/reload/status -H "X-API-Key: $API_KEY"                  # running, then done
```
A report can also be sent to the running service, without touching its disk:
```bash
curl -X POST http://127.0.0.1:8000/reports -H "X-API-Key: $API_KEY" \
  -F file=@report.pdf -F name="Acme Corp." -F currency=USD -F industry=Technology
curl -X DELETE http://127.0.0.1:8000/reports/0279901b -H "X-API-Key: $API_KEY"
```
Tried on a copy of the 5-report knowledge base: the API listed 5 companies, the update took 80 s (parse 56 s, clean 7 s,
tag 12 s, ingest 4 s), and it listed 6 companies afterwards without a restart. Parsing needs Docling, which the container
image leaves out, so on Cloud Run `?parse=true` answers 501. Only one update runs at a time (a second one answers 409).
`RAG_DATA_DIR` selects the knowledge base, as for the other commands. Measured on a copy of the 5-report knowledge base, adding a 6th report took 85 s (parse 72 s, clean 7 s, tag 2 s, ingest 4 s), and the other reports were skipped. Before `/reload` the API still listed 5 companies, after it 6, and a question about the new company was answered from its report. The full 100-report build took about 4 hours.

Rerunning `clean`, `tag` or `ingest` alone also skips unchanged reports (`--force` redoes them). `tag` only asks the LLM about new or changed reports.

Not covered: the question files and gold answers are not updated, and the API does not notice changes by itself, so `/reload` or a restart is needed.

## Postman

Import `postman/finlens.postman_collection.json` into Postman, then set the collection variables
`base_url` (local or tunnel URL) and `api_key`. The 7 requests cover both answer paths, kind detection,
a missing key (401) and an invalid body (422), with 17 test assertions.

The `Examples` folder has 7 free-form questions without a `kind`, each answer checked by hand against
the report page it comes from (for example HCA's 182 hospitals on page 10, Albany's net sales on page 58),
plus one web fallback question. Run it on its own: together with the rest of the collection it would
go over the default limit of 10 `/ask` requests per minute.

Run it from the command line with [Newman](https://github.com/postmanlabs/newman):

```bash
npx newman run postman/finlens.postman_collection.json --env-var "api_key=$API_KEY"
npx newman run postman/finlens.postman_collection.json --folder Examples --env-var "api_key=$API_KEY"
```

## Temporary public link
An alternative to Cloud Run for a short demo: [docs/public-link.md](docs/public-link.md) shows how to
expose the API running on a personal computer with a Cloudflare quick tunnel. It was written but never
run. Do not use it on a company computer, because a tunnel opens a path from the internet to the machine.
