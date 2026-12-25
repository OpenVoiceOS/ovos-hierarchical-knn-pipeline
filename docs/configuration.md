# Configuration
<!-- agent-hint
covers: pipeline stage names, the settings section, each settings key, offline setup
source: ovos_hierarchical_knn_pipeline/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: matching.md, troubleshooting.md
-->

This page tells you where the plugin goes in the pipeline and which settings it reads.

## Stages

The plugin name in the `opm.pipeline` entry point group is `ovos-hierarchical-knn-pipeline`.
It gives three stages for `intents.pipeline`.

| Stage | Matches when the best probability is at least |
|---|---|
| `ovos-hierarchical-knn-pipeline-high` | `conf_high` |
| `ovos-hierarchical-knn-pipeline-medium` | `conf_medium` |
| `ovos-hierarchical-knn-pipeline-low` | `conf_low` |

The name without a suffix is also a stage.
It tries the high, medium and low thresholds in that order.
Each stage runs the classifier again.

Short names such as `adapt-high` or `fallback-low` are not stage names.
`ovos-core` skips an unknown name and logs it.
The [README](../README.md) has a full pipeline list.

## Where the settings go

Put the settings in `intents.ovos-hierarchical-knn-pipeline`:

```json
{
  "intents": {
    "ovos-hierarchical-knn-pipeline": {
      "conf_high": 0.8,
      "ignore_intents": ["ovos-skill-weather.openvoiceos:current_temperature"]
    }
  }
}
```

When that section is empty or absent, the plugin reads `intents.ovos_hierarchical_knn_pipeline`.
Use only one of the two sections.
When the first one has any key, the plugin does not read the second one.

## Settings

| Key | Default | Effect |
|---|---|---|
| `index_dir` | none | A local index directory. When you set it, the plugin downloads nothing. |
| `hf_repo_id` | `fdemelo/ovos-hierarchical-knn-granite-97m-multilingual-r2` | The Hugging Face repository to download when `index_dir` is not set. |
| `hf_cache_dir` | none | The download cache directory. Without it, the Hugging Face cache applies. |
| `conf_high` | `0.7` | The minimum probability for the `-high` stage. |
| `conf_medium` | `0.5` | The minimum probability for the `-medium` stage. |
| `conf_low` | `0.15` | The minimum probability for the `-low` stage. |
| `ignore_intents` | `[]` | Registered intents that the plugin must not match. |
| `renormalize` | `false` | Scale the probabilities of the registered labels to a sum of 1. |
| `timeout` | `1` | The seconds to wait for each list of registered intents. |

### `ignore_intents`

Give each intent as `skill_id:intent_name`, with or without the `.intent` suffix.
The list does not apply to the [three special labels](matching.md#special-labels).

### `renormalize`

The classifier returns the best labels of its index, with their probabilities.
The plugin then removes the labels that are not registered.
With `false`, the other labels keep their probabilities.
With `true`, the plugin divides each one by their sum.
A label that stays alone then gets 1.0 and passes each threshold.

### `timeout`

The plugin asks Adapt and Padatious for their intents on the message bus.
This key is the wait for each answer.
It does not limit the time of a match.
`ovos-core` can set its own limit on a match call.
See [Intent pipeline limits](https://openvoiceos.github.io/beta-technical-manual/core/#intent-pipeline-limits).

## Run without a network

Download the index once, with the `huggingface_hub` package that `tokenizers` requires:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('fdemelo/ovos-hierarchical-knn-granite-97m-multilingual-r2', local_dir='/path/to/index')"
```

Then point the plugin at the directory:

```json
{
  "intents": {
    "ovos-hierarchical-knn-pipeline": {
      "index_dir": "/path/to/index"
    }
  }
}
```

Use only an index from a source that you trust.

---
[Home](index.md) · [Next →](matching.md)
