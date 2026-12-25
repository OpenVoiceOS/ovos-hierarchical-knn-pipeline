# OVOS Hierarchical KNN Intent Pipeline
<!-- agent-hint
covers: what the plugin does, how to install it, its settings in mycroft.conf, one match
source: ovos_hierarchical_knn_pipeline/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://openvoiceos.org) intent pipeline plugin matches an utterance to an intent by meaning.
It searches a pre-built [FAISS](https://github.com/facebookresearch/faiss) index of labelled sentences.
It selects the skill first, and then the intent of that skill.
The published index uses an IBM Granite embedding model.

The plugin matches an intent only when its index contains the intent and a skill registers it.
Three [special labels](docs/matching.md#special-labels) need no registered intent.
It reads the registered intents from the Adapt and Padatious engines.
Put their high confidence stages before the stages of this plugin.

## Install

Install from a copy of this repository, in the environment that runs OpenVoiceOS:

```bash
git clone https://github.com/OpenVoiceOS/ovos-hierarchical-knn-pipeline
uv pip install ./ovos-hierarchical-knn-pipeline
```

Release `0.0.1` on PyPI differs from these pages:

- It matches an index label to a registered intent only when both names are equal, the `.intent` suffix included.
- It calls `enable_padding` on the tokenizer, which `tokenizers` 1.0 does not have.
- It requires `ovos-workshop` below version 9 and `ovos-plugin-manager` below version 3.
- When Adapt or Padatious does not answer a sync that a bus message starts, the plugin does not sync again until a restart.
- `ignore_intents` needs the exact registered name, the `.intent` suffix included.

Then restart OpenVoiceOS.
On the first start, the plugin downloads its index and encoder from Hugging Face.
`ovos-core` loads each installed pipeline plugin, also one that is not in the pipeline list.

## Configuration

Add the stages to `intents.pipeline` in `mycroft.conf`.
That key replaces the whole default list, so keep the other stages that you use.

```json
{
  "intents": {
    "pipeline": [
      "ovos-stop-pipeline-plugin-high",
      "ovos-converse-pipeline-plugin",
      "ovos-ocp-pipeline-plugin-high",
      "ovos-padatious-pipeline-plugin-high",
      "ovos-adapt-pipeline-plugin-high",
      "ovos-hierarchical-knn-pipeline-high",
      "ovos-ocp-pipeline-plugin-medium",
      "ovos-fallback-pipeline-plugin-high",
      "ovos-stop-pipeline-plugin-medium",
      "ovos-padatious-pipeline-plugin-medium",
      "ovos-adapt-pipeline-plugin-medium",
      "ovos-hierarchical-knn-pipeline-medium",
      "ovos-fallback-pipeline-plugin-medium",
      "ovos-hierarchical-knn-pipeline-low",
      "ovos-fallback-pipeline-plugin-low"
    ],
    "ovos-hierarchical-knn-pipeline": {
      "conf_high": 0.7,
      "conf_medium": 0.5,
      "conf_low": 0.15
    }
  }
}
```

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

## Example

The user says "do i need a coat".
The test data of this repository expects `ovos-skill-weather.openvoiceos:current_temperature.intent` for that sentence.
When the weather skill registers that intent, the plugin can return it as the match.
[What the pipeline matches](docs/matching.md) gives each step.

## Documentation

| Page | What you get there |
|---|---|
| [Configuration](docs/configuration.md) | The stages, the settings and an offline setup. |
| [What the pipeline matches](docs/matching.md) | The match steps, the special labels and the languages. |
| [Troubleshooting](docs/troubleshooting.md) | Log messages, their causes and the fixes. |
| [Train an index](docs/training.md) | The scripts in `train/` and their options. |
| [Encoders](docs/encoders.md) | The embedding models that the code can load. |
| [Python API](docs/api-reference.md) | The classifier, for use without OpenVoiceOS. |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/knn-pipeline/) | The place of this plugin among the OpenVoiceOS intent pipelines. |

## Credits

Developed by [**femelo**](https://github.com/femelo) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache 2.0](LICENSE).
