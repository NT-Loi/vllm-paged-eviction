# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
KV-cache eviction module for vLLM V1.

Implements five eviction strategies:
  - "none"            : Full Cache – no eviction (baseline)
  - "streamingLLM"    : StreamingLLM (Xiao et al., 2023) – keep first
                        `initial_blocks` blocks + most-recent block
  - "inverse_key_l2"  : Inv. Key L2-Norm (Devoto et al., 2024) – evict tokens
                        with largest key L2-norm (i.e. keep lowest-norm)
  - "local"           : PagedEviction local  (EACL 2026) – evict the
                        lowest-scoring block within a topk window
  - "global"          : PagedEviction global (EACL 2026) – evict the single
                        lowest-scoring block across all evictable blocks
  - "keydiff"         : KeyDiff (Park et al., NeurIPS 2025) – evict the block
                        whose mean key is most similar to the overall mean key
                        (i.e. least distinctive)

Terminology
-----------
* "token score"  – a per-token importance score (higher → more important)
* "block score"  – aggregated per-block importance score derived from token scores
* "cache budget" – maximum number of KV-cache tokens to retain per request
* "initial_blocks" – number of leading (sink) blocks always kept unpruned
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Token-level scoring
# ---------------------------------------------------------------------------

def _score_value_l2(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Value L2-norm score per token.

    Args:
        keys:   [seq_len, num_kv_heads, head_size]
        values: [seq_len, num_kv_heads, head_size]

    Returns:
        scores: [seq_len, num_kv_heads]  (higher → more important)
    """
    return torch.norm(values, p=2, dim=-1)


def _score_key_l2(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Key L2-norm score per token."""
    return torch.norm(keys, p=2, dim=-1)


def _score_inverse_key_l2(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Inverse key L2-norm score per token (Devoto et al., 2024).

    Tokens with *small* key norms are considered important (they have large
    inverse-norm scores and are therefore retained).

    Returns:
        scores: [seq_len, num_kv_heads]
    """
    key_norms = torch.norm(keys, p=2, dim=-1)
    return torch.div(1.0, key_norms + 1e-8)


def _score_keydiff(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """KeyDiff token score (Park et al., NeurIPS 2025).

    Builds a mean-key anchor and ranks tokens by *negative* cosine similarity
    to that anchor.  Tokens that are most *dissimilar* to the mean (i.e. most
    geometrically distinctive) receive the highest score and are retained.

    Args:
        keys:   [seq_len, num_kv_heads, head_size]
        values: [seq_len, num_kv_heads, head_size]

    Returns:
        scores: [seq_len, num_kv_heads]
    """
    # mean anchor: [1, num_kv_heads, head_size]
    anchor = keys.mean(dim=0, keepdim=True)
    # cosine similarity: [seq_len, num_kv_heads]
    cos_sim = F.cosine_similarity(keys, anchor.expand_as(keys), dim=-1)
    # negate: high score = most distinctive
    return -cos_sim


# Map evict_method → token-score function
_TOKEN_SCORE_FN = {
    "value_l2": _score_value_l2,
    "key_l2": _score_key_l2,
    "inverse_key_l2": _score_inverse_key_l2,
    "keydiff": _score_keydiff,
}

# Which sub-score to use for global/local block scoring (value L2 by default)
_BLOCK_SUB_SCORE_FN = "value_l2"


# ---------------------------------------------------------------------------
# Block-level scoring
# ---------------------------------------------------------------------------

def _block_score_from_tokens(
    block_keys: torch.Tensor,
    block_values: torch.Tensor,
    evict_method: str,
) -> torch.Tensor:
    """Compute a scalar score for one block.

    Args:
        block_keys:   [block_size, num_kv_heads, head_size]
        block_values: [block_size, num_kv_heads, head_size]
        evict_method: one of {"local", "global", "inverse_key_l2", "keydiff"}

    Returns:
        scalar tensor (higher → more important; lower → evict first)
    """
    if evict_method in ("local", "global"):
        # Average value L2-norm across tokens and heads
        return torch.norm(block_values, p=2, dim=-1).mean()
    elif evict_method == "inverse_key_l2":
        key_norms = torch.norm(block_keys, p=2, dim=-1).mean()
        return 1.0 / (key_norms + 1e-8)
    elif evict_method == "keydiff":
        # Lower cosine similarity to mean = more distinctive = keep
        # Compute mean key for this block and compare to global anchor
        # (the anchor is the block's own mean for per-block scoring)
        anchor = block_keys.mean(dim=0, keepdim=True)
        cos_sim = F.cosine_similarity(
            block_keys, anchor.expand_as(block_keys), dim=-1
        ).mean()
        return -cos_sim  # high score = distinctive = keep
    else:
        raise ValueError(f"Unknown evict_method for block scoring: {evict_method}")


# ---------------------------------------------------------------------------
# KVCachePruner
# ---------------------------------------------------------------------------

class KVCachePruner:
    """Token-level KV-cache pruner.

    Used during the **prefill** phase to compress the prompt's KV tensors in
    CPU/scratch space before writing them into the paged KV cache.  The
    pruner always preserves:
      * the first ``initial_blocks * block_size`` tokens (sink/attention sink)
      * the last incomplete block (most-recent partial block)
      * all tokens whose position is ≥ (seq_len - block_size) (recent window)

    Eviction candidates are the "middle" tokens.

    Args:
        evict_method: one of the method IDs above (except "none")
        block_size:   physical KV-cache block size in tokens
        cache_budget: maximum number of tokens to keep in the KV cache
        initial_blocks: number of leading blocks to keep as attention sinks
    """

    def __init__(
        self,
        evict_method: str,
        block_size: int,
        cache_budget: int,
        initial_blocks: int = 1,
    ) -> None:
        if evict_method == "none":
            raise ValueError(
                "KVCachePruner should not be instantiated for evict_method='none'"
            )
        self.evict_method = evict_method
        self.block_size = block_size
        self.cache_budget = cache_budget
        self.initial_blocks = initial_blocks

        assert cache_budget >= 3 * block_size, (
            f"cache_budget ({cache_budget}) must be >= 3 * block_size ({block_size})"
        )

    # ------------------------------------------------------------------
    # Prompt pruning (prefill)
    # ------------------------------------------------------------------

    def get_pruned_length(self, seq_len: int) -> int:
        """Return the number of tokens that will remain after pruning."""
        if seq_len <= self.cache_budget:
            return seq_len
        remainder = seq_len % self.block_size
        sink_end = self.initial_blocks * self.block_size
        recent_start = seq_len - self.block_size - remainder
        n_middle = recent_start - sink_end
        budget_middle = self.cache_budget - sink_end - self.block_size
        budget_middle = max(budget_middle, 0)
        kept_middle = min(n_middle, budget_middle)
        n_recent = seq_len - recent_start
        return sink_end + kept_middle + n_recent

    def prune_prompt(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prune prompt KV tensors.

        Args:
            keys:   [seq_len, num_kv_heads, head_size]
            values: [seq_len, num_kv_heads, head_size]

        Returns:
            Pruned (keys, values) tensors with shape
            [pruned_len, num_kv_heads, head_size].
        """
        seq_len = keys.shape[0]
        if seq_len <= self.cache_budget:
            return keys, values

        remainder = seq_len % self.block_size
        sink_end = self.initial_blocks * self.block_size
        recent_start = seq_len - self.block_size - remainder
        recent_end = seq_len

        sink_k, sink_v = keys[:sink_end], values[:sink_end]
        middle_k = keys[sink_end:recent_start]
        middle_v = values[sink_end:recent_start]
        recent_k, recent_v = keys[recent_start:], values[recent_start:]

        n_middle = middle_k.shape[0]
        budget_middle = self.cache_budget - sink_end - self.block_size
        budget_middle = max(budget_middle, 0)
        n_prune = max(n_middle - budget_middle, 0)

        if n_prune == 0 or self.evict_method == "streamingLLM":
            # StreamingLLM: just drop the oldest middle tokens (no scoring)
            kept_middle_k = middle_k[n_prune:]
            kept_middle_v = middle_v[n_prune:]
        else:
            scores = self._token_score(middle_k, middle_v)  # [mid, heads]
            # aggregate across heads
            agg = scores.mean(dim=-1)  # [mid]
            # topk lowest scores → evict; keep the rest
            _, evict_idx = torch.topk(agg, k=n_prune, largest=False)
            mask = torch.ones(n_middle, dtype=torch.bool, device=keys.device)
            mask.scatter_(0, evict_idx, False)
            kept_middle_k = middle_k[mask]
            kept_middle_v = middle_v[mask]

        pruned_k = torch.cat([sink_k, kept_middle_k, recent_k], dim=0)
        pruned_v = torch.cat([sink_v, kept_middle_v, recent_v], dim=0)
        return pruned_k, pruned_v

    # ------------------------------------------------------------------
    # Decode eviction (block-level)
    # ------------------------------------------------------------------

    def select_block_to_evict(
        self,
        block_scores: List[float],
        topk_blocks: int = -1,
    ) -> int:
        """Choose the logical block index to evict.

        Args:
            block_scores: per-block importance scores (index 0 = oldest block)
            topk_blocks:  for "local" method – only consider the first
                          ``topk_blocks`` candidate blocks.  -1 means global
                          (consider all candidates).

        Returns:
            Logical block index in the evictable range to evict.
            Returns -1 if no eviction is needed.
        """
        # Evictable range: skip initial_blocks sinks and the last block
        n = len(block_scores)
        evictable_start = self.initial_blocks
        evictable_end = n - 1  # last block is the most-recent, never evict
        if evictable_start >= evictable_end:
            return -1

        candidates = list(range(evictable_start, evictable_end))

        if self.evict_method == "streamingLLM":
            # Always evict the oldest evictable block
            return candidates[0]

        scores_arr = [block_scores[i] for i in candidates]
        if topk_blocks > 0:
            # Local: only consider the first topk_blocks candidates
            candidates = candidates[:topk_blocks]
            scores_arr = scores_arr[:topk_blocks]

        # Evict the candidate with the lowest score
        min_idx = min(range(len(scores_arr)), key=lambda i: scores_arr[i])
        return candidates[min_idx]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _token_score(
        self, keys: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        fn = _TOKEN_SCORE_FN.get(self.evict_method)
        if fn is None:
            # For local/global, use value_l2 at the token level
            fn = _score_value_l2
        return fn(keys, values)


# ---------------------------------------------------------------------------
# BlockEvictionTracker
# ---------------------------------------------------------------------------

class BlockEvictionTracker:
    """Per-request block-level importance tracker for the decode phase.

    After each decode step the attention layer calls
    ``update_block_scores()`` with the block's accumulated L2-norm score.
    When a request's KV length exceeds the budget, the tracker identifies
    which physical block to evict.

    Attributes:
        evict_method: eviction strategy
        cache_budget: max KV-cache tokens to retain per request
        block_size:   physical KV-cache block size
        initial_blocks: number of leading sink blocks to preserve
        topk_blocks:  for "local" method, neighbourhood window size

    Internal state
    --------------
    _req_block_scores: dict[req_id, List[float]]
        Accumulated per-block importance scores (index = logical block idx).
    _req_num_tokens:   dict[req_id, int]
        Current number of KV tokens for each request.
    """

    def __init__(
        self,
        evict_method: str,
        block_size: int,
        cache_budget: int,
        initial_blocks: int = 1,
        topk_blocks: int = -1,
    ) -> None:
        self.evict_method = evict_method
        self.block_size = block_size
        self.cache_budget = cache_budget
        self.initial_blocks = initial_blocks
        self.topk_blocks = topk_blocks

        self._pruner = KVCachePruner(
            evict_method=evict_method,
            block_size=block_size,
            cache_budget=cache_budget,
            initial_blocks=initial_blocks,
        )

        # req_id → List[float]  (one entry per physical block allocated)
        self._req_block_scores: Dict[str, List[float]] = {}
        # req_id → current KV length in tokens
        self._req_num_tokens: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def add_request(self, req_id: str) -> None:
        """Register a new request."""
        self._req_block_scores[req_id] = []
        self._req_num_tokens[req_id] = 0

    def remove_request(self, req_id: str) -> None:
        """Deregister a finished/preempted request."""
        self._req_block_scores.pop(req_id, None)
        self._req_num_tokens.pop(req_id, None)

    # ------------------------------------------------------------------
    # Score update (called from attention forward)
    # ------------------------------------------------------------------

    def update_block_score(
        self,
        req_id: str,
        block_idx: int,
        score: float,
        is_new_block: bool = False,
    ) -> None:
        """Update the score of a specific block.

        Args:
            req_id:       request identifier
            block_idx:    logical block index within the request
            score:        new (or delta) importance score for this block
            is_new_block: if True, append a new entry; otherwise update in-place
        """
        if req_id not in self._req_block_scores:
            return
        scores = self._req_block_scores[req_id]
        if is_new_block or block_idx >= len(scores):
            scores.append(score)
        else:
            # Accumulate (running average / EMA could be used here)
            scores[block_idx] = (scores[block_idx] + score) / 2.0

    def set_num_tokens(self, req_id: str, num_tokens: int) -> None:
        if req_id in self._req_num_tokens:
            self._req_num_tokens[req_id] = num_tokens

    # ------------------------------------------------------------------
    # Eviction decision
    # ------------------------------------------------------------------

    def get_blocks_to_evict(
        self,
        req_ids: List[str],
        req_num_tokens: Dict[str, int],
    ) -> Dict[str, int]:
        """Return a dict mapping req_id → logical_block_index_to_evict.

        Only requests whose KV length exceeds ``cache_budget`` will have an
        entry.  Returns {} if no eviction is needed this step.
        """
        evict: Dict[str, int] = {}
        for req_id in req_ids:
            num_tokens = req_num_tokens.get(
                req_id, self._req_num_tokens.get(req_id, 0)
            )
            if num_tokens <= self.cache_budget:
                continue
            scores = self._req_block_scores.get(req_id)
            if not scores:
                continue
            blk_idx = self._pruner.select_block_to_evict(
                scores, topk_blocks=self.topk_blocks
            )
            if blk_idx >= 0:
                evict[req_id] = blk_idx
        return evict

    # ------------------------------------------------------------------
    # Batch scoring helper (called from FlashAttentionImpl)
    # ------------------------------------------------------------------

    @staticmethod
    def compute_block_score_from_kv(
        block_keys: torch.Tensor,
        block_values: torch.Tensor,
        evict_method: str,
    ) -> float:
        """Compute a scalar block score from raw KV tensors.

        Args:
            block_keys:   [block_size, num_kv_heads, head_size]
            block_values: [block_size, num_kv_heads, head_size]
            evict_method: eviction strategy name

        Returns:
            float importance score (higher → more important)
        """
        with torch.no_grad():
            s = _block_score_from_tokens(block_keys, block_values, evict_method)
        return float(s.item())
