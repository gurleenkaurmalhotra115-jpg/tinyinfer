"""Unit tests for tinyinfer upgrades: pre-allocated KVCache, top-p, repetition penalty, last_token_only, and CLI flags."""

from __future__ import annotations

import os
import numpy as np
import pytest

from tinyinfer.cli import build_parser
from tinyinfer.kv_cache import KVCache
from tinyinfer.model import gpt2_forward
from tinyinfer.sampling import sample_next_token
from tinyinfer.weights import load_gpt2_weights

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "gpt2"))


def test_kv_cache_preallocation_and_growth():
    """Verify KVCache grows smoothly past initial_capacity while maintaining exact data & views."""
    cache = KVCache(num_layers=2, initial_capacity=4)

    k1 = np.arange(1 * 2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4)
    v1 = k1 * 2.0
    ko1, vo1 = cache.update(0, k1, v1)
    assert ko1.shape == (1, 2, 3, 4)

    # Trigger geometric growth beyond initial_capacity=4
    k2 = np.ones((1, 2, 5, 4), dtype=np.float32) * 9.0
    v2 = np.ones((1, 2, 5, 4), dtype=np.float32) * 7.0
    ko2, vo2 = cache.update(0, k2, v2)

    assert cache.get_seq_len(0) == 8
    assert ko2.shape == (1, 2, 8, 4)
    np.testing.assert_allclose(ko2[:, :, :3, :], k1)
    np.testing.assert_allclose(ko2[:, :, 3:, :], k2)
    np.testing.assert_allclose(vo2[:, :, :3, :], v1)
    np.testing.assert_allclose(vo2[:, :, 3:, :], v2)

    # Truncate and ensure view shrinks cleanly
    cache.truncate(3)
    assert cache.get_seq_len(0) == 3
    assert cache.k[0].shape == (1, 2, 3, 4)
    np.testing.assert_allclose(cache.k[0], k1)


def test_sampling_repetition_penalty_discourages_repeats():
    """Verify repetition_penalty lowers probability / switches argmax away from seen tokens."""
    logits = np.array([10.0, 9.5, 1.0, -2.0], dtype=np.float32)
    # Without penalty, token 0 wins
    assert sample_next_token(logits, temperature=0.0) == 0
    # With repetition penalty 1.2 on token 0, token 0 becomes 10/1.2 = 8.33 < 9.5 -> token 1 wins
    assert sample_next_token(logits, temperature=0.0, repetition_penalty=1.2, generated_ids=[0]) == 1


def test_sampling_top_p_nucleus_filtering():
    """Verify top_p=0.5 restricts sampling strictly to the top nucleus token(s)."""
    np.random.seed(123)
    # Token 2 has overwhelming probability (> 0.99)
    logits = np.array([-10.0, -10.0, 10.0, -10.0], dtype=np.float32)
    for _ in range(10):
        tok = sample_next_token(logits, temperature=1.0, top_p=0.5)
        assert tok == 2


def test_cli_new_flags_parsing():
    """Verify --top-p, --rep-penalty, --stop-eos, --web, and --port parse accurately."""
    parser = build_parser()
    args = parser.parse_args([
        "--top-p", "0.9",
        "--rep-penalty", "1.15",
        "--stop-eos",
        "--web",
        "--port", "9090",
    ])
    assert args.top_p == 0.9
    assert args.rep_penalty == 1.15
    assert args.stop_eos is True
    assert args.web is True
    assert args.port == 9090


def test_forward_last_token_only_matches_full_logits():
    """Verify gpt2_forward(..., last_token_only=True) matches full_logits[:, -1:, :] exactly."""
    weights = load_gpt2_weights(MODEL_DIR)
    input_ids = np.array([[464, 1392, 286, 262]], dtype=np.int64)
    full_logits = gpt2_forward(input_ids, weights, last_token_only=False)
    last_logits = gpt2_forward(input_ids, weights, last_token_only=True)
    assert last_logits.shape == (1, 1, weights.vocab_size)
    np.testing.assert_allclose(last_logits, full_logits[:, -1:, :], atol=2e-4)
