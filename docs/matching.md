# What the pipeline matches
<!-- agent-hint
covers: match steps, registered intent sync, intent name suffix, special labels, match fields, languages
source: ovos_hierarchical_knn_pipeline/__init__.py, ovos_hierarchical_knn_pipeline/classifier.py, train/build_index.py, tests/fixtures/en_us_intents.jsonl
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, training.md
-->

This page tells you how an utterance becomes an intent match, and which utterances cannot.

```mermaid
flowchart TD
    U[Utterance] --> E[Encode the utterance]
    E --> D[Search the skills in the index]
    D --> I[Search the intents of the best skills]
    I --> F[Keep registered intents and allowed special labels]
    F --> T{Best probability at or above the stage threshold?}
    T -->|yes| M[Intent match]
    T -->|no| X[Next stage]
```

## One example

The user says "do i need a coat".
The file `tests/fixtures/en_us_intents.jsonl` gives `ovos-skill-weather.openvoiceos:current_temperature.intent` for that sentence.
The [live test](../tests/test_live_fixture.py) uses that file and accepts some wrong lines.
Thus the file states the expected intent, not a sure result.

1. A stage gives the utterance to the classifier.
2. The classifier returns its best labels, each with a probability.
3. The plugin keeps the weather label if the weather skill registered that intent.
4. The stage compares the probability of the best label that stays with its threshold.

A match has these fields:

| Field | Value |
|---|---|
| `match_type` | The registered intent name. |
| `skill_id` | The part of the name before the first `:`. |
| `utterance` | The first utterance of the list, here "do i need a coat". |
| `match_data` | `utterance` and `confidence`. |

The plugin puts no slot values in the match.
A skill that needs a value from the sentence, such as a city, does not get it from this plugin.

## The classifier

Each label in an index has the form `skill_id:intent_name`.
The classifier first scores the skills, then the intents of the best skills.
The index stores how many it keeps at each step.

The distance between two sentences goes from 0 to 1.
When the nearest sentence is at or below the distance `tau` of the index, its label gets probability 1.
In other cases, the sentences near the nearest one vote, and near sentences have more weight.
The code calls this the Wu-Lin pairwise estimate (Wu, Lin and Weng, 2004).

With the default `anchor_to_global`, "the nearest one" is the nearest sentence of the whole index.
This is also true when the plugin does not search the skill of that sentence.
The index has a distance `margin`.
The search can find no sentence of the searched skills within that margin of the nearest one.
The classifier then raises [an error](troubleshooting.md#singular-matrix) and gives no label.

The classifier returns only its best labels.
If the index sets `renormalize`, which is the default of the classifier, their sum is 1.
So a probability is a share among those labels, not a measure of certainty.

The index is fixed.
It does not learn the intents of a new skill.
Use Adapt or Padatious for an intent that is not in the index, or [train an index](training.md).

## Registered intents

The plugin keeps a list of registered intents from two sources.

| Engine | Request | Answer |
|---|---|---|
| Adapt | `intent.service.adapt.manifest.get` | `intent.service.adapt.manifest` |
| Padatious | `intent.service.padatious.manifest.get` | `intent.service.padatious.manifest` |

The plugin reads both lists when it loads.
It reads them again 3 seconds after each of these messages:

- `mycroft.ready`
- `register_intent`
- `padatious:register_intent`
- `detach_intent`
- `detach_skill`

While one sync runs, the plugin ignores these messages.
When no engine answers, or both lists are empty, the plugin keeps the list that it has.
When only one engine answers, the list holds only the intents of that engine.

The plugin searches only the skills that have a registered intent, and the skills of the special labels.
Before the first list arrives, it searches the whole index.

### The `.intent` suffix

An index label and a registered name are the same intent when only the `.intent` suffix differs.
The match carries the registered name, because the skill listens to that name.

## Special labels

Three labels need no registered intent.
The plugin allows each one when the session pipeline has a stage of the matching plugin.

| Label | Match type | Skill id | Session pipeline must have |
|---|---|---|---|
| `ocp:play` | `ovos.common_play.play_search` | `ovos.common_play` | `ovos-ocp-pipeline-plugin` |
| `common_query:common_query` | `common_query.question` | `common_query.openvoiceos` | `ovos-common-query-pipeline-plugin` |
| `stop:stop` | `mycroft.stop` | `stop.openvoiceos` | `ovos-stop-pipeline-plugin` |

A session without a pipeline list uses `intents.pipeline` from `mycroft.conf`.
A call of a match method from Python with `message=None` allows all three labels.
`ignore_intents` does not remove them.

These labels match only the exact spelling in the table.
The published index names them with the `.intent` suffix, so they do not match with it.
An index from the [training scripts](training.md) has no suffix, so they can match with it.
With such an index, the `-low` stage can return `mycroft.stop` at a probability of 0.15 or more.

## Languages

The plugin does not read the language of the utterance.
The index decides which languages work, and this code does not list the languages of the published index.

`train/build_index.py` keeps these languages when you give no `--langs`:

| Language | In the default |
|---|---|
| pt-PT | yes, as `pt` |
| pt-BR | yes, as `pt` |
| es-CO | yes, as `es` |
| fr-FR | yes, as `fr` |
| it-IT | yes, as `it` |
| de-DE | yes, as `de` |
| nl-NL | yes, as `nl` |
| da-DK | yes, as `da` |
| kab | no |
| hi-IN | no |
| bn-IN | no |
| mwr | no |
| ca | yes, as `ca` |
| en | yes, as `en` |
| eu | yes, as `eu` |
| gl | yes, as `gl` |

The script compares the `lang` column as text.
With the default, it drops a row whose tag is `pt-PT`.

## References

- Wu, T.-F., Lin, C.-J. and Weng, R. C. (2004).
  Probability Estimates for Multi-class Classification by Pairwise Coupling.
  Journal of Machine Learning Research 5, 975–1005.
  <https://jmlr.org/papers/v5/wu04a.html>

---
[← Prev](configuration.md) · [Home](index.md) · [Next →](troubleshooting.md)
