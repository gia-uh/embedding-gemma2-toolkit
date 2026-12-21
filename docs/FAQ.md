# FAQ

**Is there more than one model?**
No. One engine/model family (`embeddinggemma-2`, 740M) with four quantization
variants of the same weights/space. `fp16`/`q4f16` are not catalogued for CPU.

**Do I have to choose a task when indexing?**
No. The default is universal mode: raw content, no prefixes, one index. Task
prefixes are optional explicit recipes (`search`, `clustering`, ...); an index
built with one optimized recipe must be queried with the matching format, which
is why `ViewStore` keeps each task in its own isolated view.

**How much precision do I lose without prefixes?**
The model card only says qualitatively that omitting the prefix still works but
reduces precision; the paper evaluates with the seven task instructions and has
no no-prefix ablation. Measure it on your labelled corpus.

**Do media get prefixes?**
Never. Image, audio and video are raw in every view/task; in mixed inputs the
prefix applies only to the text part. Pure media vectors are identical across
views (same preprocessing profile).

**Can I reuse one index for text and image queries?**
Yes: all modalities share the 768d space, so a text, image, audio, video or
mixed query can be compared against all indexed vectors. Only the contract
(model, variant, dimensions, task recipe, media preprocessing) must match.

**What does a prefix change?**
It is text concatenated before tokenization; the transformer attention and
mean pooling then produce a different vector. It does not change weights,
dimensions or the model, and it is not stored as a label on the vector.

**Are classification probabilities calibrated?**
No. `classify` returns cosine similarity to label embeddings (symmetric
`classification` prefix), not calibrated probabilities. `threshold` only flags
low scores.

**Why `q4-a8` instead of `q4`?**
Audio is the modality most affected by 4-bit quantization; `q4-a8` keeps the
audio encoder at q8 while text/vision are q4. It is a curated mapping of files
from the same pinned revision, not a new model.

**Why is `fp16` missing?**
Upstream `fp16`/`q4f16` builds target GPU/WebGPU; they stay out of the CPU
catalog until measured on `CPUExecutionProvider`. (Also never use PyTorch fp16
with this model — use bf16/fp32; the ONNX CPU path uses float32 I/O.)

**Why does changing variant/dimension/task require a new index?**
Variant changes weights and therefore vectors; task/role changes the vector via
prefixes; dimensions change vector length. For views, vectors are stored at
768d so changing the effective MRL dimension only projects/renormalizes. If you
change model/variant/preprocessing, rebuild or create a new store.

**Does it download anything automatically?**
No. Only `etk models download` uses the network. Tests and bench never
download. `EmbeddingModel` raises `model_not_downloaded` with the exact command
to run.

**Why no PyTorch/Transformers dependency?**
The ONNX CPU path needs only `onnxruntime`, `tokenizers`, `Pillow` and NumPy;
the preprocessing contract was ported into `adapters/processor.py`. This keeps
install size and startup light and avoids fp16/bf16 PyTorch pitfalls.
