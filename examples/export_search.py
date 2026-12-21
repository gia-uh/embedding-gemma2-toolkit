"""Export a corpus and search the portable index.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/export_search.py ./docs /tmp/etk-index.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from embedding_toolkit import EmbeddingIndex, EmbeddingModel, ExportConfig, export_corpus


def main() -> None:
    corpus = Path(sys.argv[1] if len(sys.argv) > 1 else "./docs")
    index_path = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/etk-index.jsonl")
    with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
        summary = export_corpus(
            model,
            corpus,
            index_path,
            ExportConfig(task="universal", chunk_size=256, chunk_overlap=32, modalities=("text",)),
        )
        print("exported:", summary.count, "records into", summary.output)
        index = EmbeddingIndex.from_export(index_path)
        space = index.space
        if space.task == "universal":
            query = model.embed_text("installation guide", dimensions=space.dimensions)
        else:
            query = model.embed_query("installation guide", task=space.task, dimensions=space.dimensions)
        for hit in index.search(query.vector, top_k=3):
            print(round(hit.score, 4), hit.id)
        print("space:", space.id[:12], "dims:", space.dimensions)


if __name__ == "__main__":
    main()
