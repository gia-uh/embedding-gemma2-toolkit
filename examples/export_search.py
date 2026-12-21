"""Export a corpus and search the portable index.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/export_search.py [CORPUS_DIR] [INDEX_PATH]

Without CORPUS_DIR a tiny temporary text corpus is created.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from embedding_toolkit import EmbeddingIndex, EmbeddingModel, ExportConfig, export_corpus


def main() -> None:
    index_path = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/etk-index.jsonl")
    temp: tempfile.TemporaryDirectory[str] | None = None
    if len(sys.argv) > 1:
        corpus = Path(sys.argv[1])
    else:
        temp = tempfile.TemporaryDirectory(prefix="etk-corpus-")
        corpus = Path(temp.name)
        (corpus / "aurora.md").write_text(
            "Charged particles from the Sun excite gases in the upper atmosphere, "
            "producing the northern lights.\n",
            encoding="utf-8",
        )
        (corpus / "billing.md").write_text(
            "An invoice was charged twice to the credit card; support should issue "
            "a refund.\n",
            encoding="utf-8",
        )
    try:
        with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
            summary = export_corpus(
                model,
                corpus,
                index_path,
                ExportConfig(
                    task="universal",
                    chunk_size=256,
                    chunk_overlap=32,
                    modalities=("text",),
                ),
            )
            print("exported:", summary.count, "records into", summary.output)
            index = EmbeddingIndex.from_export(index_path)
            space = index.space
            if space.task == "universal":
                query = model.embed_text(
                    "what causes the northern lights", dimensions=space.dimensions
                )
            else:
                query = model.embed_query(
                    "what causes the northern lights",
                    task=space.task,
                    dimensions=space.dimensions,
                )
            for hit in index.search(query.vector, top_k=3):
                print(round(hit.score, 4), hit.id)
            print("space:", space.id[:12], "dims:", space.dimensions)
    finally:
        if temp is not None:
            temp.cleanup()


if __name__ == "__main__":
    main()
