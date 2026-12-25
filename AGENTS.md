# AGENTS.md

OVOS intent pipeline plugin: a two-stage k-NN search over sentence embeddings in a FAISS index.
Package `ovos_hierarchical_knn_pipeline`, entry point `ovos-hierarchical-knn-pipeline` in `opm.pipeline`.

## Map

| Path | Content |
|---|---|
| `ovos_hierarchical_knn_pipeline/__init__.py` | The plugin: settings, intent sync, filter, match stages |
| `ovos_hierarchical_knn_pipeline/classifier.py` | Build, load, download and predict |
| `ovos_hierarchical_knn_pipeline/encoders.py` | The three encoders and `load_encoder` |
| `ovos_hierarchical_knn_pipeline/version.py` | Set by CI. Do not edit |
| `train/` | Scripts that prepare data and build an index |
| `tests/` | Unit tests, `ovoscope` tests, one live test with `tests/fixtures/` |
| `docs/` | User and developer pages, `check_examples.py` |

## Commands

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]" pytest-timeout
.venv/bin/pytest tests                                  # build-tests.yml, coverage.yml
ruff check                                              # lint.yml
OVOSCOPE_LIVE=1 .venv/bin/pytest tests/test_live_fixture.py -v --timeout=900   # live_tests.yml
python3 docs/check_examples.py                          # pages against the source
```

The live test downloads the published index and needs a network.

## Rules that tests or workflows enforce

- A pull request to `dev` runs the tests on each Python version that `build-tests.yml` lists.
- `live_tests.yml` runs when the package, the live test or its fixture changes.
  It fails when more than one fifth of the fixture lines miss their intent.
- `opm-check.yml` requires that the plugin is found and has the pipeline interface.
- `license_check.yml` checks the licenses of the dependencies.
- An index label and a registered name match with or without `.intent` (`tests/test_pipeline.py`).
- The three special labels match their exact spelling only (`tests/test_pipeline.py`).
- `GraniteEncoder` pads to the longest text of a batch and cuts at 256 tokens (`tests/test_granite_tokenizer.py`).

## Docs

A change of a setting, a default, a bus message, a special label, a script option or a signature needs a docs change.
`docs/check_examples.py` compares those tables with the source and imports only the standard library.
