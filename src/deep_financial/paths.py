"""Data locations, in one module with no heavy imports.

Pipeline steps import paths from here instead of from each other. Importing
deep_financial.pipeline.parse just for a path would load Docling and torch, and torch's OpenMP
runtime crashes the vector search of the same process on macOS.

The data directory defaults to data/erc2. Set the environment variable RAG_DATA_DIR to
use another one, for example data/erc2_full for the 100-report knowledge base, so
a big build never touches the one the API and the evaluation use. Relative paths are
resolved from the project root. (This is an environment variable, not a .env setting,
because this module must not import anything heavy.)
"""

import os
from pathlib import Path


def find_project_root(start: Path) -> Path:
    """The folder that holds pyproject.toml, looking upwards from `start`.

    In a checkout this is the repository. In the container the package sits in
    /app/.venv/lib/python3.12/site-packages, and the folder with pyproject.toml is /app. A fixed
    number of `.parent` steps would be right in one and wrong in the other. If nothing is found,
    the working directory is used.
    """
    for folder in start.resolve().parents:
        if (folder / "pyproject.toml").exists():
            return folder
    return Path.cwd()


PROJECT_ROOT = find_project_root(Path(__file__))
_override = os.environ.get("RAG_DATA_DIR")
DATA_DIR = (
    (PROJECT_ROOT / _override).resolve() if _override else PROJECT_ROOT / "data" / "erc2"
)  # an absolute override wins: PROJECT_ROOT / "/abs/path" == "/abs/path"

PDF_DIR = DATA_DIR / "pdf_reports"  # download
PARSED_DIR = DATA_DIR / "parsed"  # parse: full Docling JSON
PAGES_DIR = DATA_DIR / "pages"  # parse: raw per-page Markdown
CLEAN_DIR = DATA_DIR / "pages_clean"  # clean
METADATA_PATH = DATA_DIR / "metadata.json"  # tag
INDEX_DIR = DATA_DIR / "indexes"  # ingest: chunks.json, the text of every chunk
MILVUS_PATH = DATA_DIR / "milvus.db"  # ingest: the vectors (Milvus Lite)
RUNS_DIR = DATA_DIR / "runs"  # evaluate


def is_fresh(outputs: list[Path], inputs: list[Path]) -> bool:
    """True if every output exists and is at least as new as every input.

    This is how a stage knows it can skip a report: adding one report leaves the others'
    outputs newer than their inputs, and replacing a report makes its outputs stale.
    """
    if not all(o.exists() for o in outputs) or not all(i.exists() for i in inputs):
        return False
    return min(o.stat().st_mtime for o in outputs) >= max(i.stat().st_mtime for i in inputs)
