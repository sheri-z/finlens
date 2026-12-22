#!/bin/sh
# Copy what the API needs at run time into deploy/kb (used by the Dockerfile).
# The PDFs, the Docling output and the raw pages are only needed to build the knowledge base.
#   scripts/package_kb.sh                          # from data/erc2_full, with the Milvus Lite file
#   scripts/package_kb.sh data/erc2                # from another knowledge base
#   VECTORS=no scripts/package_kb.sh               # without vectors: the deployed service reads
#                                                  # them from Zilliz Cloud (MILVUS_URI)
set -eu
SRC="${1:-data/erc2_full}"
DEST="deploy/kb"
VECTORS="${VECTORS:-yes}"
NEEDED="metadata.json subset.csv indexes pages_clean"
[ "$VECTORS" = "yes" ] && NEEDED="$NEEDED milvus.db"
for need in $NEEDED; do
  [ -e "$SRC/$need" ] || { echo "$SRC/$need not found; build the knowledge base first" >&2; exit 1; }
done
rm -rf "$DEST"
mkdir -p "$DEST/indexes"
cp "$SRC/metadata.json" "$SRC/subset.csv" "$DEST/"
cp "$SRC"/indexes/*.chunks.json "$DEST/indexes/"   # the text of the chunks (the .faiss files are not needed)
cp -R "$SRC/pages_clean" "$DEST/"
if [ "$VECTORS" = "yes" ]; then
  cp -R "$SRC/milvus.db" "$DEST/"
  rm -f "$DEST/milvus.db/LOCK"                     # Milvus Lite creates it again
fi
du -sh "$DEST"
