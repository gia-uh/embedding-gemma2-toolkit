"""Image, audio, video and mixed inputs in the shared 768d space.

Run after downloading a variant:

    etk models download embeddinggemma-2 --variant q8
    python examples/multimodal.py
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from embedding_toolkit import EmbeddingModel


def main() -> None:
    with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
        image = Image.new("RGB", (64, 64), (96, 140, 200))
        image_result = model.embed_image(image)

        # Direct arrays need no media extra: mono 16 kHz float32 audio and
        # decoded video frames (PIL images or HWC arrays).
        t = np.arange(16_000, dtype=np.float32) / 16_000.0
        waveform = 0.1 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        audio_result = model.embed_audio(waveform)

        frames = [
            Image.new("RGB", (64, 64), (100 + 20 * index, 120, 160))
            for index in range(2)
        ]
        video_result = model.embed_video(frames)

        # Mixed input: media are raw; the optional task prefix affects only text.
        mixed_result = model.embed_mixed(
            "post <|image|> about the northern lights",
            images=[image],
            task="search",
            role="query",
        )

        # MRL: truncate and re-normalize without re-embedding.
        image_256 = model.embed_image(image, dimensions=256)

        for label, result in (
            ("image", image_result),
            ("audio", audio_result),
            ("video", video_result),
            ("mixed", mixed_result),
            ("image-256", image_256),
        ):
            print(
                label,
                result.modality,
                result.vector.shape,
                "tokens:",
                result.usage.total_tokens,
                "task:",
                result.task,
            )


if __name__ == "__main__":
    main()
