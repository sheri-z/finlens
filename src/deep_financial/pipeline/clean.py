"""Clean parsed reports: re-export compact Markdown per page and check text quality.

Reads parsed/<sha1>.docling.json (no re-parsing) and writes pages_clean/<sha1>.json
in the same format as pages/: {"sha1", "page_count", "pages": [{"page", "text"}]}.

Most noise is fixed by Docling export options:
    compact_tables      drop the column-alignment padding (16-52% of characters)
    escape_html=False   keep "&" instead of "&amp;"
    escape_underscores  keep "_" instead of "\\_"
    image_placeholder   drop "<!-- image -->" lines (we do not use images)
The few regexes below handle what export options cannot: symbol-font leftovers (control
codes, private-use glyphs, the replacement character), dot leaders and extra whitespace.

It also flags documents with a broken text layer (glyph codes, garbled words).
Those should be re-parsed with `deep_financial.pipeline.parse --ocr`, which replaces broken
pages with OCR.

Usage:
    # skips reports that are already cleaned
    uv run python -m deep_financial.pipeline.clean
    uv run python -m deep_financial.pipeline.clean --force    # clean everything again
"""

import argparse
import json
import re

from docling_core.types.doc import DoclingDocument

from deep_financial.paths import CLEAN_DIR, PAGES_DIR, PARSED_DIR, is_fresh

EXPORT_OPTIONS = dict(
    compact_tables=True,
    escape_html=False,
    escape_underscores=False,
    image_placeholder="",
)

# Characters that carry no information. They come from PDF symbol fonts (bullets, arrows,
# check boxes) whose glyphs were mapped to control codes, private-use code points or the
# replacement character. Tab and newline are kept.
JUNK_CHARACTERS = "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd]"

# (pattern, replacement) applied in order
REGEX_RULES = [
    (re.compile(JUNK_CHARACTERS), ""),  # symbol-font leftovers
    (re.compile(r"\s*\.{4,}\s*"), " "),  # table-of-contents dot leaders
    (re.compile(r"[ \t]+\n"), "\n"),  # trailing spaces
    (re.compile(r"\n{3,}"), "\n\n"),  # extra blank lines left by removed images
]

# Signs of a broken text layer
GLYPH_ARTIFACTS = re.compile(r"GLYPH<|/uni[0-9A-F]{4}|\(cid:\d+\)")
WORD = re.compile(r"[A-Za-z]{3,}")
VOWEL = re.compile(r"[aeiouyAEIOUY]")
MAX_VOWELLESS_SHARE = 0.05  # normal English text is well under 2%


def clean_text(text: str) -> str:
    for pattern, repl in REGEX_RULES:
        text = pattern.sub(repl, text)
    return text.strip()


def quality(text: str) -> dict:
    words = WORD.findall(text)
    vowelless = sum(1 for w in words if not VOWEL.search(w))
    return {
        "glyph_artifacts": len(GLYPH_ARTIFACTS.findall(text)),
        "vowelless_share": vowelless / max(len(words), 1),
    }


def clean_document(path) -> dict:
    doc = DoclingDocument.load_from_json(path)
    sha1 = path.name.removesuffix(".docling.json")
    pages = [
        {"page": n, "text": clean_text(doc.export_to_markdown(page_no=n, **EXPORT_OPTIONS))}
        for n in range(1, len(doc.pages) + 1)
    ]
    return {"sha1": sha1, "page_count": len(pages), "pages": pages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="clean reports that are already done")
    args = parser.parse_args()
    paths = sorted(PARSED_DIR.glob("*.docling.json"))
    if not paths:
        raise SystemExit(f"nothing in {PARSED_DIR}; run deep_financial.pipeline.parse first")
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    for path in paths:
        sha1 = path.name.removesuffix(".docling.json")
        if not args.force and is_fresh([CLEAN_DIR / f"{sha1}.json"], [path]):
            print(f"{sha1[:8]}  skip (already cleaned)")
            continue
        result = clean_document(path)
        sha1 = result["sha1"]
        (CLEAN_DIR / f"{sha1}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

        raw = json.loads((PAGES_DIR / f"{sha1}.json").read_text())
        before = sum(len(p["text"]) for p in raw["pages"])
        text = "\n".join(p["text"] for p in result["pages"])
        q = quality(text)
        broken = q["glyph_artifacts"] > 0 or q["vowelless_share"] > MAX_VOWELLESS_SHARE
        shrink = 1 - len(text) / before
        print(
            f"{sha1[:8]}  {before:>7} -> {len(text):>7} chars ({shrink:4.0%} smaller)"
            f"  glyphs={q['glyph_artifacts']}  vowelless={q['vowelless_share']:.1%}"
            f"  {'BROKEN: re-parse with --ocr' if broken else 'ok'}"
        )


if __name__ == "__main__":
    main()
