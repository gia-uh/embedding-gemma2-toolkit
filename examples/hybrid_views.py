"""Hybrid views: universal default + isolated task-optimized views.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/hybrid_views.py /tmp/etk-views
"""

from __future__ import annotations

import sys
from pathlib import Path

from embedding_toolkit import EmbeddingModel, ViewStore


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/etk-views")
    with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
        store = ViewStore(root, model)
        store.ingest("note-1", text="Charged particles excite gases in the upper atmosphere.", title="Aurora", metadata={"lang": "en"})
        store.ingest("note-2", text="Invoice charged twice on my credit card.", metadata={"lang": "en"})
        # Pure media sources would be reused across views without re-embedding.
        store.add_view("search", task="search")
        store.add_view("clustering", task="clustering")
        print("views:", list(store.views()))
        for hit in store.query("search", text="northern lights", top_k=2):
            print("search:", hit.id, round(hit.score, 4))
        for hit in store.query("universal", text="aurora", top_k=2):
            print("universal:", hit.id, round(hit.score, 4))


if __name__ == "__main__":
    main()
