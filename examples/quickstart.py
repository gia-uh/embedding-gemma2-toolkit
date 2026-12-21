"""Minimal local example: universal mode vs explicit task recipes.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np

from embedding_toolkit import EmbeddingModel


def main() -> None:
    with EmbeddingModel("embeddinggemma-2", variant="q8", dimensions=768) as model:
        # 1. Universal mode (default): raw content, one vector, no task decision.
        a = model.embed("The northern lights are caused by solar particles.")
        b = model.embed("Charged particles excite gases in the upper atmosphere.")
        print("universal cosine:", round(float(np.dot(a.vector, b.vector)), 4))

        # 2. Optional optimized search recipe: document format + query format.
        doc = model.embed_document("Charged particles excite gases.", title="Aurora")
        query = model.embed_query("What causes the northern lights?", task="search")
        print("search cosine:", round(float(np.dot(query.vector, doc.vector)), 4))

        # 3. Mixed input: media are always raw; task prefix applies to text only.
        #    model.embed_mixed("post <|image|>", images=["photo.jpg"], task="search", role="query")
        print("dimensions:", query.dimensions, "tokens:", query.usage.total_tokens)


if __name__ == "__main__":
    main()
