# Python API
<!-- agent-hint
covers: the classifier class and the plugin class, for use from Python
source: ovos_hierarchical_knn_pipeline/classifier.py, ovos_hierarchical_knn_pipeline/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: encoders.md, training.md
-->

This page is for use of the classifier without OpenVoiceOS.

## Example

```python
from ovos_hierarchical_knn_pipeline.classifier import HierarchicalPairKNNClassifier

clf = HierarchicalPairKNNClassifier.from_pretrained()
clf.set_active_domains(["ovos-skill-weather.openvoiceos"])
for label, prob in clf.predict_proba(["do i need a coat"])[0].items():
    print(label, prob)
```

`from_pretrained` downloads the published index when the cache does not have it.
`predict_proba` also prints progress messages.

## Load and build

| Method | Use |
|---|---|
| `from_disk(index_dir)` | Load an index from a directory. |
| `from_pretrained(repo_id, cache_dir, revision)` | Download an index from Hugging Face and load it. Each argument is optional. |
| `build(documents, labels, index_dir, embeddings)` | Build an index and save it. With `embeddings`, the method encodes nothing. |

```python
clf = HierarchicalPairKNNClassifier(classes=labels, model_path="/path/to/encoder")
clf.build(documents=sentences, labels=labels, index_dir="/path/to/index")
```

## Predict

| Method | Returns |
|---|---|
| `predict_proba(documents, level, batch_size)` | For each input, a dict from label to probability. |
| `predict(documents, level)` | For each input, the best label. |
| `set_active_domains(domains)` | Nothing. It limits the search to these skills. `None` or an empty list removes the limit. |
| `get_depth()` | The number of parts in a label. |

`documents` is a list of texts or a float array of embeddings.
`level=1` gives skills instead of intents.
`set_active_domains` also removes the limit when the index has none of the skills.

## Constructor

`classes` is the list of labels.
The other arguments have these defaults:

| Argument | Default |
|---|---|
| `k` | `10` |
| `n` | `5` |
| `sep` | `":"` |
| `nlist` | `1024` |
| `pq_m` | `16` |
| `nprobe` | `32` |
| `model_path` | `"m2v-labse"` |
| `gamma` | `1.0` |
| `tau` | `0.05` |
| `margin` | `0.1` |
| `anchor_to_global` | `True` |
| `renormalize` | `True` |
| `encoder_file` | `None` |

`from_disk` takes these values from the `meta.pkl` file of the index.

## The plugin class

`HierarchicalKNNIntentPipeline(bus, config)` is a `ConfidenceMatcherPipeline` of `ovos-plugin-manager`.
It has `match_high`, `match_medium` and `match_low`.
Each one takes `utterances`, `lang` and `message`, and returns an `IntentHandlerMatch` or `None`.
See [What the pipeline matches](matching.md).

---
[← Prev](encoders.md) · [Home](index.md)
