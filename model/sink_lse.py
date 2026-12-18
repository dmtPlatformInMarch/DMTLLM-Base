"""LSE sink implementation shared by validation and the opt-in training backend."""

from __future__ import annotations

import importlib
import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from .attention import TrainingAttention


def stable_sink_gate(lse_real, sink):
    """Equivalent to sigmoid(LSE-sink), preserving tiny gradients near gate=1."""
    # sigmoid(x).backward uses y*(1-y), which becomes zero when y rounds to 1.
    # The softplus derivative keeps the small exp(-x) term instead.
    return torch.exp(-F.softplus(sink.float() - lse_real.float()))


def lse_api():
    module = importlib.import_module("torch.nn.attention.flex_attention")
    return "return_aux" if hasattr(module, "AuxRequest") else "return_lse"


@lru_cache(maxsize=2)
def _kernel(backend):
    module = importlib.import_module("torch.nn.attention.flex_attention")
    if lse_api() == "return_aux":
        request = module.AuxRequest(lse=True)

        def attention(q, k, v, mask, scale):
            out, aux = module.flex_attention(
                q, k, v, block_mask=mask, scale=scale,
                enable_gqa=True, return_aux=request,
            )
            return out, aux.lse
    else:
        def attention(q, k, v, mask, scale):
            return module.flex_attention(
                q, k, v, block_mask=mask, scale=scale,
                enable_gqa=True, return_lse=True,
            )
    return torch.compile(
        attention, backend="aot_eager" if backend == "flex-test" else "inductor",
        fullgraph=True,
    )


@lru_cache(maxsize=16)
def _real_mask(length, window, device, compile_mask):
    from torch.nn.attention.flex_attention import create_block_mask

    def allowed(batch, head, query, key):
        valid = key <= query
        if window is not None:
            valid = valid & (key > query - window)
        return valid

    return create_block_mask(
        allowed, None, None, length, length, device=device, _compile=compile_mask,
    )


def lse_sink_attention(query, key, value, sink, *, scale, window, backend="flex"):
    """Self-attention with real-key LSE, a zero-value sink and differentiable gate."""
    if backend not in {"flex", "flex-test"}:
        raise ValueError("backend must be flex or flex-test")
    if backend == "flex" and query.device.type != "cuda":
        raise ValueError("flex requires CUDA; use flex-test for CPU correctness tests")
    if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4
            or key.shape != value.shape or query.shape[0] != key.shape[0]
            or query.shape[-2:] != key.shape[-2:]):
        raise ValueError("expected self-attention Q/K/V [B,H,T,D] with equal B,T,D")
    if (sink.ndim != 1 or sink.numel() != query.shape[1]
            or query.shape[1] % key.shape[1]):
        raise ValueError("sink must have one value per Q head and GQA heads must divide")
    mask = _real_mask(query.shape[-2], window, str(query.device), backend == "flex")
    ordinary, lse_real = _kernel(backend)(query, key, value, mask, scale)
    # LSE stays connected to Q/K. Casting the gate to BF16 before multiplying
    # would lose precision unnecessarily; cast only the final head output.
    gate = stable_sink_gate(lse_real, sink.view(1, -1, 1))
    return (ordinary.float() * gate.unsqueeze(-1)).to(ordinary.dtype)


class LSEAttention(TrainingAttention):
    """LSE attention with exactly the original training parameter layout."""

    def forward(self, hidden_states):
        if self.dropout:
            raise ValueError("LSE validation requires dropout=0")
        batch, length, _ = hidden_states.shape
        query = self.rope(self._split_heads(self.q_proj(hidden_states), self.n_heads))
        key = self.rope(self._split_heads(self.k_proj(hidden_states), self.n_kv_heads))
        value = self._split_heads(self.v_proj(hidden_states), self.n_kv_heads)
        context = lse_sink_attention(
            query, key, value, self.sink_logit,
            scale=math.sqrt(self.attn_mult / self.head_dim),
            window=self.local_window if self.attention_type == "local" else None,
            backend=self.backend,
        )
        return self.o_proj(context.transpose(1, 2).contiguous().view(batch, length, self.d_model))


# Keep standalone validation callers compatible with the original entry point.
LSEValidationAttention = LSEAttention
