"""Block-sparse FlexAttention with a differentiable zero-value sink."""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

from hparam_search.model import GroupedQueryAttention


@lru_cache(maxsize=8)
def _block_mask(length: int, window: int | None, device: str):
    from torch.nn.attention.flex_attention import create_block_mask

    def allowed(batch, head, query, key):
        ordinary = (key < length) & (key <= query)
        if window is not None:
            ordinary = ordinary & (key > query - window)
        return (key == length) | ordinary

    # One mask is shared across batches, heads and all layers of the same type.
    return create_block_mask(
        allowed, B=None, H=None, Q_LEN=length, KV_LEN=length + 1,
        device=device, _compile=True,
    )


@lru_cache(maxsize=2)
def _flex_kernel(backend: str):
    from torch.nn.attention.flex_attention import flex_attention

    # aot_eager exercises FlexAttention's score-mod autograd on small CPU tests.
    # The training path always compiles with Inductor on CUDA.
    return torch.compile(
        flex_attention, backend="aot_eager" if backend == "flex-test" else "inductor",
        fullgraph=True,
    )


def sink_attention(
    query: Tensor, key: Tensor, value: Tensor, sink: Tensor, *,
    scale: float, window: int | None, backend: str = "flex",
) -> Tensor:
    """Append one zero KV entry whose score is the learnable per-Q-head sink.

    The extra entry is visible outside the causal/local mask. It has no position
    embedding, changes no sequence or parameter shapes, and contributes only to
    the softmax denominator. score_mod captures sink without detaching it.
    """
    if backend not in {"flex", "flex-test"}:
        raise ValueError(f"unsupported fused attention backend: {backend}")
    if backend == "flex" and query.device.type != "cuda":
        raise ValueError("flex training requires CUDA; use reference for CPU smoke tests")
    length = query.shape[-2]
    key = torch.cat((key, torch.zeros_like(key[..., :1, :])), dim=-2)
    value = torch.cat((value, torch.zeros_like(value[..., :1, :])), dim=-2)

    def scores(score, batch, head, query_index, key_index):
        return torch.where(key_index == length, sink[head].to(score.dtype), score)

    if backend == "flex-test":
        from torch.nn.attention.flex_attention import create_block_mask

        def allowed(batch, head, q, k):
            ordinary = (k < length) & (k <= q)
            if window is not None:
                ordinary = ordinary & (k > q - window)
            return (k == length) | ordinary

        mask = create_block_mask(allowed, None, None, length, length + 1, device=query.device)
    else:
        mask = _block_mask(length, window, str(query.device))
    return _flex_kernel(backend)(
        query, key, value, score_mod=scores, block_mask=mask,
        scale=scale, enable_gqa=True,
    )


class TrainingAttention(GroupedQueryAttention):
    """Keep reference projections/state-dict names and replace only attention."""

    backend: str = "flex"

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.backend == "reference":
            return super().forward(hidden_states)
        if self.dropout:
            raise ValueError("the FlexAttention training path requires dropout=0")
        batch, length, _ = hidden_states.shape
        query = self.rope(self._split_heads(self.q_proj(hidden_states), self.n_heads))
        key = self.rope(self._split_heads(self.k_proj(hidden_states), self.n_kv_heads))
        value = self._split_heads(self.v_proj(hidden_states), self.n_kv_heads)
        context = sink_attention(
            query, key, value, self.sink_logit,
            scale=math.sqrt(self.attn_mult / self.head_dim),
            window=self.local_window if self.attention_type == "local" else None,
            backend=self.backend,
        )
        context = context.transpose(1, 2).contiguous().view(batch, length, self.d_model)
        return self.o_proj(context)
