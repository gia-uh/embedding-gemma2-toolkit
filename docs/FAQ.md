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

**What does `threads="auto"` do?**
It picks one thread per physical core available to the process, capped at 8
(ORT's CPU kernels stop scaling well before high core counts). Pass a positive
integer to override it: `EmbeddingModel(..., threads=4)`, `etk embed --threads 4`,
`etk serve --threads 4` or `etk config set threads 4`. The default is `auto`
for the library, CLI and server.

**Why is ONNX Runtime the only engine? Can we make CPU faster?**
Under the current contract — same pinned ONNX `q8` graph, same preprocessing,
four modalities and 280 image tokens — ONNX Runtime CPU is the ceiling: its
portable session options gave no gain and the bottleneck is the 8-bit
`MatMulNBits` kernel (plus `MultiHeadAttention`). OpenVINO was faster on vision
(~1.48×) but broke text parity (cosine 0.811); `accuracy_level=4` gave only
1.12× and changed vectors (cosine 0.99933); LiteRT-LM limits image tokens to
140, has no video in `EmbeddingEngine` and audio only in the 740M; CPU-Max/GGUF
is not a general library and targets AVX-VNNI; requantization/QDQ creates a
different model. All were rejected and are not retried. The measured state and
full evidence are in [BENCH.md](BENCH.md#threads-and-cpu-performance-boundary).

**Would requantizing the ONNX to QDQ make it faster?**
It would create another quantized model with different effective weights,
scales and numerical errors, so it is not an equivalent optimization and would
require re-embedding and revalidation. It is out of scope unless explicitly
authorized. The pinned `q8` weights, quantization and preprocessing stay
unchanged.
