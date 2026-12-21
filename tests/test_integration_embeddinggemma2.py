from __future__ import annotations

import pytest
from PIL import Image

from embedding_toolkit import EmbeddingModel, ModelStore

pytestmark = pytest.mark.integration


def test_real_model_text_image_and_dimensions() -> None:
    store = ModelStore()
    entry = store.get("embeddinggemma-2", "q8")
    if entry is None:
        pytest.skip(
            "embeddinggemma-2@q8 is not in the default toolkit cache; download it first"
        )
    with EmbeddingModel("embeddinggemma-2", variant="q8", strict=True) as model:
        text = model.embed_text("hola mundo")
        assert text.dimensions == 768
        assert text.vector.shape == (768,)
        assert float((text.vector @ text.vector)) == pytest.approx(1.0, abs=1e-4)
        query = model.embed_query("hola", task="search")
        document = model.embed_document("hola mundo", title="Doc", task="search")
        assert float(query.vector @ document.vector) > -1.01
        dims = model.embed_text("hola mundo", dimensions=256)
        assert dims.vector.shape == (256,)
        assert float((dims.vector @ dims.vector)) == pytest.approx(1.0, abs=1e-4)
        image = Image.new("RGB", (64, 64), (120, 80, 200))
        image_result = model.embed_image(image)
        assert image_result.dimensions == 768 and image_result.usage.image_tokens > 0
        assert float((image_result.vector @ image_result.vector)) == pytest.approx(
            1.0, abs=1e-4
        )
