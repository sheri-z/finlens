# PDF parsing and chunking

How an annual report becomes searchable text. All numbers are from the 100-report knowledge base
(14,454 pages) unless stated otherwise.

```
PDF -> parse (Docling) -> pages/ (Markdown per page) -> clean -> pages_clean/
    -> chunk (300 tokens, 50 overlap) -> embed -> Milvus (vectors) + chunks.json (text)
```

## 1. Parsing with Docling

[Docling](https://github.com/docling-project/docling) reads the PDF layout (headings, paragraphs,
tables, page headers and footers) and exports Markdown. It was chosen over plain text extraction
because annual reports are mostly tables, and a table that loses its rows and columns loses its meaning.

- Table structure recognition is on. Tables become Markdown tables.
- Page numbers are kept: the output is one Markdown text per page, 1-based. Every later step
  carries the page number, so an answer can cite the page it came from.
- The full Docling document is saved as JSON (`parsed/<sha1>.docling.json`), so cleaning can
  re-export the text with other options without parsing the PDF again.
- OCR is off by default. Most reports have a good text layer, and OCR is much slower (see section 2).

Cost: 12,503 s for 14,454 pages (0.87 s per page) on one CPU machine, running at low priority next
to other work. Page counts per report range from 11 to 1,043 (median 126). 103 pages came out
empty, for example blank or picture-only pages.

## 2. When the text layer is broken: OCR

Some PDFs have a text layer that does not match what is printed, because the fonts map letters to
the wrong codes. The page looks fine on screen, but the extracted text is garbage. For example,
a page of the MGM Resorts report was extracted as
`RYHU LWV HVWLPDWHG XVHIXO OLIH RI VHYHQ \HDUV`, which is "over its estimated useful life of seven
years" with every letter shifted by three.

Detection (`pipeline/clean.py`): ordinary English has few words without a vowel (under 2%). A report is
flagged when more than 5% of its words have no vowel, or when it contains glyph-code artifacts.
On the 100 reports, 3 were flagged: MongoDB (29%), Rapid7 (34%) and MGM Resorts (37%).

Fix: `parse --ocr <sha1 prefixes>` runs Docling with OCR (RapidOCR) and replaces a page's text layer
by OCR when the layer is broken. OCR is slow, 4 to 5 seconds per page here:

| Report | Pages | Time | Words without a vowel, before | after |
|---|---|---|---|---|
| MongoDB | 180 | 789 s | 29.1% | 0.3% |
| Rapid7 | 108 | 524 s | 34.1% | 0.3% |
| MGM Resorts | 120 | 609 s | 37.0% | 1.6% |

All three now pass the check, and the text is readable. OCR is not perfect: in the MongoDB report
some letters are dropped in ordinary words (`f ilures`, `dversely`, `nd`). I did not check how
well the numbers in tables survive OCR. Only 3 of the 100 benchmark questions concern these reports, and all three
have the gold answer N/A, so the benchmark score does not show the difference. For a real use,
it is the difference between a report that cannot be searched and one that can.

Not covered: scanned documents without any text layer were not in this set, so that case was only
tried on a single picture-only page.

## 3. Cleaning

`pipeline/clean.py` exports the text again from the saved Docling JSON:

- Compact tables: Docling pads Markdown table cells so that the columns line up. The padding is
  useless for a model and costs tokens. Removing it is the largest saving.
- No HTML escaping (`&` stays `&`), no `\_`, no image placeholders.
- A few regular expressions remove symbol-font leftovers (control characters, private-use glyphs,
  the replacement character), table-of-contents dot leaders and repeated whitespace.

Result on the 100 reports: 65.3 million characters before, 49.1 million after (25% smaller),
before the three OCR reports were redone.

## 4. Chunking

`pipeline/ingest.py` splits every page into chunks:

- Size 300 tokens, overlap 50 tokens, counted with the `cl100k_base` tokenizer (the tokenizer
  of the embedding model). The splitter is LangChain's `RecursiveCharacterTextSplitter` for
  Markdown: it tries to break at headings first, then paragraphs, then lines, then words, so a
  chunk usually ends at a natural boundary.
- Chunks never cross a page boundary and each carries its page number. A hit is expanded to its
  whole page before the LLM reads it, because the figure that answers a question is often in a table
  right next to the sentence that was matched.
- The overlap repeats the last 50 tokens of a chunk at the start of the next one. A fact that falls
  on a boundary then appears whole in at least one of the two chunks.

Result: 58,758 chunks. Token count per chunk: mean 205, median 232, 5th percentile 33, 95th
percentile 298, maximum 302. 4.1 chunks per page on average (pages with text), at most 22.
4,008 chunks (6.8%) have fewer than 50 tokens: page ends, short headings, small tables.

Why small chunks: one embedding vector for a whole page averages many topics, so the detail a
question asks about gets lost. A 300-token chunk is about one topic.

## 5. What was not compared

The chunk size and overlap come from the original competition approach and were not tuned here.
There is no experiment with other sizes. The effect of cleaning on retrieval was not measured
separately either; only the size reduction was. The retrieval quality of the whole system is
reported in the README (Hit@10 0.81 on the questions that have gold pages).
