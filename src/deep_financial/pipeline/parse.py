"""Parse annual report PDFs into per-page Markdown with Docling.

For each PDF two files are written:
    parsed/<sha1>.docling.json   full Docling document (layout, tables, metadata),
                                 kept so later steps can re-export without re-parsing
    pages/<sha1>.json            {"sha1", "page_count", "pages": [{"page", "text"}]}
                                 with 1-based page numbers and Markdown text per page

OCR is off by default, following the original approach: parse the text layer first,
and only OCR documents whose text turns out to be broken (see the cleaning step).
With --ocr, Docling also checks each page's text layer and reads pages whose layer is
broken (glyphs not mapped to real characters) with full-page OCR instead; other pages
keep their text layer. Plain OCR alone would only read pictures inside pages.

Reports that are already parsed are skipped, so a long run can be interrupted and started again.
A report that fails is reported and skipped; the others still run, and the exit code is 1.
Files are written to a temporary name first and renamed, so an interrupted run leaves no
half-written file. The pages file is written last: its presence marks a report as done.

Usage:
    uv run python -m deep_financial.pipeline.parse              # all reports not parsed yet
    # only reports whose sha1 starts with this
    uv run python -m deep_financial.pipeline.parse aa781901
    # parse again, even if already parsed
    uv run python -m deep_financial.pipeline.parse --force
    # OCR, replace broken text layers (implies --force)
    uv run python -m deep_financial.pipeline.parse --ocr ...
"""

import argparse
import json
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import OcrAutoOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from deep_financial.paths import PAGES_DIR, PARSED_DIR, PDF_DIR


def build_converter(ocr: bool) -> DocumentConverter:
    options = PdfPipelineOptions(
        do_ocr=ocr,
        ocr_options=OcrAutoOptions(replace_broken_text_layer=True),
        do_table_structure=True,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def is_parsed(pdf: Path) -> bool:
    return (PAGES_DIR / f"{pdf.stem}.json").exists()  # written last


def parse_pdf(converter: DocumentConverter, pdf: Path) -> dict:
    doc = converter.convert(pdf).document
    docling_json = PARSED_DIR / f"{pdf.stem}.docling.json"
    tmp = docling_json.with_name(docling_json.name + ".tmp")
    doc.save_as_json(tmp)
    tmp.replace(docling_json)

    page_count = len(doc.pages)
    pages = [
        {"page": n, "text": doc.export_to_markdown(page_no=n)} for n in range(1, page_count + 1)
    ]
    result = {"sha1": pdf.stem, "page_count": page_count, "pages": pages}
    write_atomic(PAGES_DIR / f"{pdf.stem}.json", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prefixes", nargs="*", help="sha1 prefixes to parse (default: all)")
    parser.add_argument("--force", action="store_true", help="parse reports that are already done")
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="enable OCR and replace broken text layers (implies --force)",
    )
    args = parser.parse_args()

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if args.prefixes:
        pdfs = [p for p in pdfs if p.stem.startswith(tuple(args.prefixes))]
    if not pdfs:
        raise SystemExit(f"no PDFs found in {PDF_DIR}; run deep_financial.pipeline.download first")

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    converter = build_converter(args.ocr)

    force = args.force or args.ocr
    failures = []
    for number, pdf in enumerate(pdfs, 1):
        label = f"[{number}/{len(pdfs)}] {pdf.stem[:8]}"
        if is_parsed(pdf) and not force:
            print(f"{label}  skip (already parsed)", flush=True)
            continue
        start = time.perf_counter()
        try:
            result = parse_pdf(converter, pdf)
        except Exception as exc:  # one bad PDF must not stop a run of hundreds of pages
            failures.append(pdf.stem)
            print(f"{label}  FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        chars = sum(len(p["text"]) for p in result["pages"])
        empty = sum(1 for p in result["pages"] if not p["text"].strip())
        print(
            f"{label}  {result['page_count']:>4} pages  {chars:>8} chars  "
            f"{empty:>3} empty pages  {time.perf_counter() - start:6.1f}s",
            flush=True,
        )
    if failures:
        raise SystemExit(f"{len(failures)} report(s) failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
