"""Key-Value (KV) Cache for efficient autoregressive transformer decoding.

During generation, past Key and Value representations are invariant to newly generated
tokens. Instead of recomputing Q, K, and V across the full sequence at each step O(N^2),
we cache past K and V tensors and only project Q, K, and V for the single newly generated
token O(N).

Tensor Shapes:
    Cached Key for layer i:   (B, n_head, past_len, head_dim)
    Cached Value for layer i: (B, n_head, past_len, head_dim)
    New Key chunk:            (B, n_head, T_new, head_dim)
    New Value chunk:          (B, n_head, T_new, head_dim)
    Updated Key/Value:        (B, n_head, past_len + T_new, head_dim)
"""

from __future__ import annotations
import numpy as np


class KVCache:
    """Manages Key-Value states across all transformer layers for incremental decoding."""

    def __init__(self, num_layers: int = 12, initial_capacity: int = 128) -> None:
        """Initialize empty cache for the specified number of layers.

        Args:
            num_layers: Total number of transformer layers (default 12 for GPT-2 small).
            initial_capacity: Initial sequence capacity to pre-allocate per layer.
        """
        self.num_layers = num_layers
        self.initial_capacity = initial_capacity
        # Active zero-copy slice views per layer: each (B, n_head, seq_len, head_dim)
        self.k: list[np.ndarray | None] = [None] * num_layers
        self.v: list[np.ndarray | None] = [None] * num_layers
        # Pre-allocated contiguous backing buffers to avoid per-step np.concatenate copies
        self._k_buf: list[np.ndarray | None] = [None] * num_layers
        self._v_buf: list[np.ndarray | None] = [None] * num_layers
        self._seq_lens: list[int] = [0] * num_layers

    def _ensure_capacity(
        self,
        layer_idx: int,
        needed_len: int,
        batch_size: int,
        n_head: int,
        head_dim: int,
        dtype: np.dtype,
    ) -> None:
        """Allocate or geometrically grow the backing buffer for a layer if needed."""
        buf_k = self._k_buf[layer_idx]
        if buf_k is None:
            cap = max(self.initial_capacity, needed_len)
            self._k_buf[layer_idx] = np.empty((batch_size, n_head, cap, head_dim), dtype=dtype)
            self._v_buf[layer_idx] = np.empty((batch_size, n_head, cap, head_dim), dtype=dtype)
            return

        current_cap = buf_k.shape[2]
        if needed_len > current_cap:
            new_cap = max(current_cap * 2, needed_len)
            new_k = np.empty((batch_size, n_head, new_cap, head_dim), dtype=dtype)
            new_v = np.empty((batch_size, n_head, new_cap, head_dim), dtype=dtype)
            old_len = self._seq_lens[layer_idx]
            if old_len > 0:
                new_k[:, :, :old_len, :] = buf_k[:, :, :old_len, :]
                new_v[:, :, :old_len, :] = self._v_buf[layer_idx][:, :, :old_len, :]
            self._k_buf[layer_idx] = new_k
            self._v_buf[layer_idx] = new_v

    def update(
        self,
        layer_idx: int,
        k_new: np.ndarray,
        v_new: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Append newly computed Key and Value states to the cache for the given layer.

        Args:
            layer_idx: Index of the transformer layer (0 <= layer_idx < num_layers).
            k_new: New key tensor of shape (B, n_head, T_new, head_dim).
            v_new: New value tensor of shape (B, n_head, T_new, head_dim).

        Returns:
            Tuple of (k_total, v_total) containing all past + current keys and values,
            each with shape (B, n_head, past_len + T_new, head_dim).
        """
        assert 0 <= layer_idx < self.num_layers, f"Invalid layer_idx: {layer_idx}"

        B, n_head, t_new, head_dim = k_new.shape
        old_len = self._seq_lens[layer_idx]
        new_len = old_len + t_new

        self._ensure_capacity(layer_idx, new_len, B, n_head, head_dim, k_new.dtype)

        self._k_buf[layer_idx][:, :, old_len:new_len, :] = k_new
        self._v_buf[layer_idx][:, :, old_len:new_len, :] = v_new
        self._seq_lens[layer_idx] = new_len

        # Expose zero-copy slice views matching exact logical shape
        self.k[layer_idx] = self._k_buf[layer_idx][:, :, :new_len, :]
        self.v[layer_idx] = self._v_buf[layer_idx][:, :, :new_len, :]

        return self.k[layer_idx], self.v[layer_idx]

    def get_seq_len(self, layer_idx: int = 0) -> int:
        """Return the current sequence length stored in the cache.

        Args:
            layer_idx: Layer to inspect (default: 0).

        Returns:
            Number of tokens currently cached.
        """
        return self._seq_lens[layer_idx]

    def truncate(self, length: int) -> None:
        """Roll back the cache to a specified sequence length (used in speculative decoding).

        Args:
            length: Target sequence length to retain. If <= 0, cache is cleared.
        """
        if length <= 0:
            self.clear()
            return

        for i in range(self.num_layers):
            if self._seq_lens[i] > length and self._k_buf[i] is not None:
                self._seq_lens[i] = length
                self.k[i] = self._k_buf[i][:, :, :length, :]
                self.v[i] = self._v_buf[i][:, :, :length, :]

    def clear(self) -> None:
        """Reset and wipe all cached states."""
        self.k = [None] * self.num_layers
        self.v = [None] * self.num_layers
        self._k_buf = [None] * self.num_layers
        self._v_buf = [None] * self.num_layers
        self._seq_lens = [0] * self.num_layers

    def get_memory_bytes(self) -> int:
        """Compute the total memory in bytes currently occupied by cached tensors.

        Returns:
            Total RAM usage of the cache in bytes.
        """
        total = 0
        for i in range(self.num_layers):
            if self.k[i] is not None:
                total += self.k[i].nbytes
            if self.v[i] is not None:
                total += self.v[i].nbytes
        return total

    def copy(self) -> KVCache:
        """Create an independent deep copy of this KV-cache.

        Returns:
            New KVCache instance with duplicate array buffers.
        """
        new_cache = KVCache(num_layers=self.num_layers, initial_capacity=self.initial_capacity)
        for i in range(self.num_layers):
            seq_len = self._seq_lens[i]
            if seq_len > 0 and self._k_buf[i] is not None:
                new_cache._k_buf[i] = np.copy(self._k_buf[i])
                new_cache._v_buf[i] = np.copy(self._v_buf[i])
                new_cache._seq_lens[i] = seq_len
                new_cache.k[i] = new_cache._k_buf[i][:, :, :seq_len, :]
                new_cache.v[i] = new_cache._v_buf[i][:, :, :seq_len, :]
        return new_cache
