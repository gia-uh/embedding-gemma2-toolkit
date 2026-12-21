"""Zero-shot classification and symmetric task recipes.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/classify.py
"""

from __future__ import annotations

from embedding_toolkit import EmbeddingModel


def main() -> None:
    labels = {
        "facturación": "cobros, facturas y reembolsos",
        "soporte": "ayuda técnica con la aplicación",
        "ventas": "planes, precios y compras",
    }
    with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
        result = model.classify(
            "Se me cobró dos veces en la tarjeta y quiero un reembolso.",
            labels,
            threshold=0.4,
        )
        # Scores are cosine similarities, not calibrated probabilities.
        print("label:", result.label, "score:", round(result.score, 4))
        for label, score in result.ranked(3):
            print(" ", label, round(score, 4))
        print("below_threshold:", result.below_threshold)

        # Symmetric recipes use the same prefix on every text.
        a = model.embed_text("aurora boreal", task="similarity", dimensions=256)
        b = model.embed_text("luces del norte", task="similarity", dimensions=256)
        print("similarity:", round(float(a.vector @ b.vector), 4), "dims:", a.dimensions)


if __name__ == "__main__":
    main()
