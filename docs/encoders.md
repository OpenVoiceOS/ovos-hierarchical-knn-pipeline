# Encoders
<!-- agent-hint
covers: the three encoder classes, how the code selects one, their packages
source: ovos_hierarchical_knn_pipeline/encoders.py, ovos_hierarchical_knn_pipeline/classifier.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: training.md, api-reference.md
-->

This page tells you which embedding models the code loads and how it selects one.

## Selection

`load_encoder(model_path)` looks for these files in order and takes the first one:

| File in the model directory | Encoder |
|---|---|
| `onnx/model_q4.onnx` | `EmbeddingGemmaEncoder` |
| `onnx/model_quint8_avx2.onnx` | `GraniteEncoder` |
| `onnx/model_uint8.onnx` | `GraniteEncoder` |
| `onnx/model.onnx` | `GraniteEncoder` |
| none of these | `StaticModelEncoder` |

`load_encoder(model_path, onnx_filename=...)` always gives a `GraniteEncoder` for that file.

An index that is built with `GraniteEncoder` records its ONNX file name, and the plugin loads that file.
An index that is built with another encoder records no file name, and the plugin uses the table above.
No setting in `mycroft.conf` selects another file.

The training scripts pass `--encoder-file`, with the default `model.onnx`.
So they encode CSV input with `GraniteEncoder` only.

## The classes

| Class | Model | Text before encoding | Package |
|---|---|---|---|
| `GraniteEncoder` | IBM Granite embeddings in ONNX. Takes the first token. | Unchanged. | `onnxruntime`, `tokenizers` |
| `EmbeddingGemmaEncoder` | EmbeddingGemma in ONNX. | A prefix for documents and another for queries. | `onnxruntime`, `transformers` |
| `StaticModelEncoder` | A `model2vec` static model. | Unchanged. | `model2vec` |

The plugin depends on `onnxruntime` and `tokenizers`.
It does not depend on `transformers` or `model2vec`.
Install the package yourself if you use that encoder.

`GraniteEncoder` reads `tokenizer.json` and cuts a text at 256 tokens.
The name `model_quint8_avx2.onnx` marks the file that is quantised for CPUs with AVX2.

Each class has `dim`, `encode_documents` and `encode_queries`.
The vectors have length 1.

```python
from ovos_hierarchical_knn_pipeline.encoders import load_encoder

encoder = load_encoder("/path/to/encoder")
vectors = encoder.encode_queries(["do i need a coat"])
print(encoder.dim, vectors.shape)
```

Use only a model from a source that you trust.

---
[← Prev](training.md) · [Home](index.md) · [Next →](api-reference.md)
