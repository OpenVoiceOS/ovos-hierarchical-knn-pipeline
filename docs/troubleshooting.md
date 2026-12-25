# Troubleshooting
<!-- agent-hint
covers: log and error messages of the plugin, their causes and the fixes
source: ovos_hierarchical_knn_pipeline/__init__.py, ovos_hierarchical_knn_pipeline/classifier.py, ovos_hierarchical_knn_pipeline/encoders.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, matching.md
-->

This page gives the messages that the plugin or `ovos-core` writes, and what to do.

## The plugin loads

One of these lines shows that the index is loaded:

- `Loaded HierarchicalKNN pipeline from: '<directory>'`
- `HierarchicalKNN index downloaded and loaded.`

## `Unknown pipeline matcher`

The name in `intents.pipeline` has no installed plugin.
Check the [stage names](configuration.md#stages).
Check also that the plugin is in the environment that runs `ovos-core`.

## `Failed to load pipeline plugin`

Read the error after the plugin name.
A download error means that the plugin cannot get the index from Hugging Face.
[Run without a network](configuration.md#run-without-a-network).

## `No KNN predictions match registered intents`

No label among the best ones is registered or allowed.
Check these causes:

- The skill has not registered its intents. See [Registered intents](matching.md#registered-intents).
- Neither Adapt nor Padatious answers the request for its intents.
- The index does not contain the intent. Another stage must match it.
- The answer is slower than `timeout`. Increase `timeout`.

## `Singular matrix`

The classifier cannot calculate the probabilities, so the plugin gives no match.
The search found no sentence of a searched skill near [the nearest sentence of the index](matching.md#the-classifier).
These are the causes:

- The nearest sentence belongs to a skill that the plugin does not search, because it has no registered intent.
  Install that skill, and make sure that it registers its intents.
- In an IVF index, a search that is limited to some skills reads 1 cell.
  It can miss a near sentence.

For the first cause, you can also [train an index](training.md) with `--no-anchor-to-global`.
For the second cause, train an index with an `--nlist` value above the number of sentences divided by 256.
The index is then a flat index, and the search reads all sentences of the searched skills.

`ovos-core` release 2.1.1 does not catch this error, so no later stage gets the utterance.
`ovos-core` prerelease 2.3.0a1 and later versions log `raised while matching` and continue with the next stage.

## No match and no warning

The best registered label is below the threshold of each stage.
At the debug log level, `discarding match` lines show the label and the threshold.

## `Embedding dimension mismatch`

The encoder is not the one that built the index.
Build the index again with the encoder that you use.

## `Requested encoder file not found`

The index names an ONNX file that is not in `<model>/onnx/`.
The path of the model is in the `meta.pkl` file of the index.
See [The model path](training.md#the-model-path).

## `ImportError` for `model2vec` or `transformers`

The code selected an [encoder](encoders.md) whose package is not a dependency of the plugin.
For `model2vec`, the usual cause is a model path without an ONNX file.

## The match is not the one that you expect

Move the stages of this plugin later in the pipeline, after the exact matchers.
To block one intent, add it to `ignore_intents`.

---
[← Prev](matching.md) · [Home](index.md) · [Next →](training.md)
