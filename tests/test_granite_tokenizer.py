"""What GraniteEncoder feeds the model, with the installed ``tokenizers``."""
import json
from unittest.mock import patch

import numpy as np
import pytest

from ovos_hierarchical_knn_pipeline.encoders import GraniteEncoder

VOCAB = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "turn": 3, "on": 4, "lights": 5}


class _Session:
    """Records each feed and answers a hidden state of the right shape."""

    def __init__(self, *args, **kwargs):
        self.feeds = []

    def run(self, _outputs, feed):
        self.feeds.append(feed)
        return [np.ones((*feed["input_ids"].shape, 4), dtype=np.float32)]


@pytest.fixture
def encoder(tmp_path):
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": VOCAB, "unk_token": "[UNK]"},
    }))
    with patch("onnxruntime.InferenceSession", _Session):
        return GraniteEncoder(str(tmp_path))


def test_a_short_text_is_padded_to_the_longest_of_its_batch(encoder):
    encoder.encode_documents(["turn on lights", "turn"])
    feed, = encoder._session.feeds
    assert feed["input_ids"].tolist() == [[3, 4, 5], [3, 0, 0]]
    assert feed["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_a_single_query_has_a_full_attention_mask(encoder):
    encoder.encode_queries(["turn on"])
    feed, = encoder._session.feeds
    assert feed["input_ids"].tolist() == [[3, 4]]
    assert feed["attention_mask"].tolist() == [[1, 1]]


def test_a_long_text_is_cut_at_256_tokens(encoder):
    encoder.encode_queries(["turn " * 300])
    feed, = encoder._session.feeds
    assert feed["input_ids"].tolist() == [[3] * 256]
