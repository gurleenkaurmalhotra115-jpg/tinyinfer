"""Sampling strategies for autoregressive token generation in pure NumPy."""

from __future__ import annotations
import numpy as np
from tinyinfer.tensor_ops import softmax


def sample_next_token(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_ids: list[int] | np.ndarray | None = None,
) -> int:
    """Sample a single token index from unnormalized vocabulary logits.

    Args:
        logits: 1D array of logits for the vocabulary of shape (vocab_size,).
        temperature: Temperature scaling factor. If 0.0, performs deterministic greedy argmax.
        top_k: Optional top-k filter keeping only the k highest probability tokens.
        top_p: Nucleus sampling probability threshold (0 < top_p <= 1.0). Default 1.0 (disabled).
        repetition_penalty: Penalizes tokens already present in generated_ids (>1.0 discourages repeats).
        generated_ids: Sequence of token IDs seen/generated so far for repetition penalty.

    Returns:
        Sampled token integer index.
    """
    working_logits = logits

    # 1. Optional Repetition Penalty (CTRL / HuggingFace formulation)
    if repetition_penalty is not None and repetition_penalty != 1.0 and generated_ids is not None:
        if len(generated_ids) > 0:
            working_logits = working_logits.copy()
            unique_ids = np.unique(np.asarray(generated_ids, dtype=np.int64))
            selected = working_logits[unique_ids]
            working_logits[unique_ids] = np.where(
                selected > 0,
                selected / repetition_penalty,
                selected * repetition_penalty,
            )

    # 2. Greedy argmax if temperature is zero or near zero
    if temperature <= 1e-5:
        return int(np.argmax(working_logits))

    # 3. Scale logits by temperature
    scaled_logits = working_logits / temperature

    # 4. Optional Top-K truncation
    if top_k is not None and top_k > 0:
        k = min(top_k, len(scaled_logits))
        threshold = np.partition(scaled_logits, -k)[-k]
        scaled_logits = np.where(scaled_logits < threshold, -1e9, scaled_logits)

    # 5. Softmax to obtain probabilities
    probs = softmax(scaled_logits, axis=-1)

    # 6. Optional Top-P (Nucleus) filtering
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        cumulative_probs = np.cumsum(sorted_probs)

        # Keep tokens up to and including the first token that pushes cumsum >= top_p
        sorted_remove = cumulative_probs > top_p
        sorted_remove[1:] = sorted_remove[:-1].copy()
        sorted_remove[0] = False

        remove_mask = np.zeros_like(probs, dtype=bool)
        remove_mask[sorted_indices] = sorted_remove
        probs = np.where(remove_mask, 0.0, probs)

    # 7. Stochastic sampling according to probability distribution
    prob_sum = np.sum(probs)
    if prob_sum <= 0.0:
        return int(np.argmax(working_logits))
    probs = probs / prob_sum
    return int(np.random.choice(len(probs), p=probs))
