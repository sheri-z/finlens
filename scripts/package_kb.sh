#!/bin/sh
# Copy what the API needs at run time into deploy/kb (used by the Dockerfile).
# The PDFs, the Docling output and the raw pages are only needed to build the knowledge base.
#   scripts/package_kb.sh                   # from data/erc2_full
#   scripts/package_kb.sh data/erc2         # from another knowledge base
set -eu
SRC="${1:-data/erc2_full}"
DEST="deploy/kb"
for need in metadata.json indexes pages_clean milvus.db; do
  [ -e "$SRC/$need" ] || { echo "$SRC/$need not found; build the knowledge base first" >&2; exit 1; }
done
rm -rf "$DEST"
mkdir -p "$DEST"
cp "$SRC/metadata.json" "$DEST/"
mkdir -p "$DEST/indexes"
cp "$SRC"/indexes/*.chunks.json "$DEST/indexes/"   # the text of the chunks (the .faiss files are not needed)
cp -R "$SRC/pages_clean" "$SRC/milvus.db" "$DEST/"
rm -f "$DEST/milvus.db/LOCK"                       # Milvus Lite creates it again
du -sh "$DEST"
