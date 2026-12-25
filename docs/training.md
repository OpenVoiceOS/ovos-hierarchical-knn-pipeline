# Train an index
<!-- agent-hint
covers: the scripts in train/, their inputs, options and outputs, the index files
source: train/, ovos_hierarchical_knn_pipeline/classifier.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: encoders.md, configuration.md
-->

This page tells you how to build an index from your own labelled sentences.

## Before you start

Run the scripts from a copy of this repository, with the `train` extra:

```bash
uv pip install -e ".[train]"
```

You need an [encoder](encoders.md) directory with `onnx/model.onnx` and `tokenizer.json`.
The directory can have `onnx/model_quint8_avx2.onnx` or `onnx/model_uint8.onnx` instead of `onnx/model.onnx`.
Then add `--encoder-file <name>` to the commands of steps 2 and 3.
For CSV input, add it to the command of step 4 too.

Your CSV file needs these columns:

| Column | Content |
|---|---|
| `label` | `skill_id:intent_name`, for example `ovos-skill-weather.openvoiceos:current_temperature`. |
| `sentence` | One example sentence. It can have `{slot}` names. |
| `lang` | The language code of the sentence, for example `en`. |

`train/build_index.py` also accepts `domain` and `intent` columns instead of `label`.

## Steps

1. Clean the data.
   The script removes the `.intent` suffix from labels and fills `{slot}` names with invented values.

```bash
python train/preprocess_data.py dataset/raw_intents.csv dataset/intents_clean.csv
```

2. Balance the labels. This step is optional.
   The script writes a Parquet file with the embeddings.

```bash
python train/balance_dataset.py --input dataset/intents_clean.csv --output dataset/intents_balanced.parquet --model /path/to/encoder
```

3. If you skip step 2, encode the data. This step is also optional.

```bash
python train/encode_dataset.py --input dataset/intents_clean.csv --output dataset/intents_encoded.parquet --model /path/to/encoder
```

4. Build the index.
   Give `--dataset` the output file of the last step that you did:
   `dataset/intents_balanced.parquet`, `dataset/intents_encoded.parquet` or `dataset/intents_clean.csv`.

```bash
python train/build_index.py --dataset dataset/intents_balanced.parquet --index-dir models/index --model /path/to/encoder --tau 0.05
```

The script then loads the index and prints its prediction for 5 rows of the data.

## What the balance step does

| Rows of one label | Action |
|---|---|
| 1 000 000 or more | Keeps 5000 rows from k-means clusters. |
| More than 5000 | Takes a sample of about 5000 rows across the languages. |
| Fewer than 100 | Adds rows with other slot values, then with Gemini paraphrases. |
| Other counts | Keeps all rows. |

The paraphrases need the `GEMINI_API_KEY` environment variable.
Without it, the script skips them.

## Options of `build_index.py`

| Option | Default | Effect |
|---|---|---|
| `--dataset` | `dataset/merged_intents_dataset_full.csv` | The CSV or Parquet input. |
| `--index-dir` | `models/edge_index` | The output directory. |
| `--model` | `models/granite-97m-onnx` | The encoder directory. The index stores this value. |
| `--langs` | `en pt es fr it de nl ca gl da eu` | The language codes to keep, separated by spaces. |
| `--min-count` | `10` | The script drops a label with fewer rows. |
| `--nlist` | `1024` | The number of IVF cells. |
| `--pq-m` | `16` | The number of PQ parts of one vector. |
| `--nprobe` | `32` | The number of IVF cells that a search of the whole index reads. A search that is limited to some skills, as each intent search is, reads 1 cell. |
| `--k` | `5` | The neighbourhood size of the probability estimate. |
| `--n` | `4` | The number of skills, and then of labels, that the classifier keeps. |
| `--gamma` | `1.0` | The decay of the weight with distance. `0` gives equal weights. |
| `--tau` | `0.5` | The distance at or below which the nearest sentence wins. |
| `--margin` | `0.1` | The width of the neighbourhood after the nearest sentence. |
| `--anchor-to-global` | `True` | Measure the neighbourhood from the nearest sentence of the whole index. |
| `--encoder-file` | `model.onnx` | The ONNX file for CSV input. |
| `--sanity-only` | `False` | Build nothing. Only check an existing index. |

The classifier itself has a `tau` default of 0.05.
The script has 0.5, which lets the nearest sentence win much more often.
The command in step 4 sets 0.05.

With fewer than `nlist` × 256 sentences, the index is a flat index without IVF and PQ.

## The model path

The index stores the `--model` value in `meta.pkl`.
The plugin reads that path on the device.

- An absolute path must exist on the device.
- A path that starts with `.` is relative to the index directory when the plugin loads it.
- Another relative path is relative to the working directory of the process.

The script loads the encoder also for Parquet input.
For CSV input, the index records the `--encoder-file` value.
For Parquet input, the script selects the encoder with the [selection table](encoders.md#selection).
It records the file name when that encoder is `GraniteEncoder`, and no file name in other cases.

To publish an index with its encoder, put the encoder files in the index directory.
Run the script from that directory, with full paths to the script and the data, `--model .` and `--index-dir .`.

The index directory has `index.faiss`, `label_ids.npy`, `class_names.npy`, `class_to_train_ids.pkl` and `meta.pkl`.

To use the index, set [`index_dir`](configuration.md#settings).
To download it, upload the directory to a Hugging Face repository and set `hf_repo_id`.

## Analysis scripts

`train/create_diverse_subset.py` keeps the most different sentences of each label.
It takes no options.
It reads `train/output/dataset/encoded_intents_dataset_granite_97m.parquet`.
It writes `train/output/diverse_subset.csv`, a statistics file and plots.

```bash
python train/create_diverse_subset.py
```

`train/detect_multimodality.py` reports labels whose sentences make separate groups.
It writes `class_topology_report.csv`, or the file that `--output` names.

```bash
python train/detect_multimodality.py dataset/intents_encoded.parquet --output report.csv
```

---
[← Prev](troubleshooting.md) · [Home](index.md) · [Next →](encoders.md)
