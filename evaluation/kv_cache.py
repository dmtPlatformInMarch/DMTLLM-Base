"""Single-request cached inference for exported DMTLLM models."""

import math

import torch


def _rotate(x, cosine, sine):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)


class KVCache:
    """Store unexpanded GQA heads. All layers share the export's static RoPE."""

    def __init__(self, model, capacity):
        if model.training or not 0 < capacity <= model.config.max_seq_len:
            raise ValueError("KV cache requires eval mode and capacity within the context limit")
        self.model = model
        self.capacity = capacity
        self.position = 0
        self.layers = []
        weight = model.token_embedding.weight
        rope = model.layers[0].attention.rope
        self.positions = torch.arange(capacity, device=weight.device)
        angles = torch.outer(self.positions.float() / getattr(rope, "factor", 1), rope.inv_freq.float())
        factor = getattr(rope, "attention_factor", 1)
        self.cosine = (angles.cos() * factor).to(weight.dtype)
        self.sine = (angles.sin() * factor).to(weight.dtype)
        for layer in model.layers:
            attn = layer.attention
            self.layers.append(weight.new_empty(2, attn.n_kv_heads, capacity, attn.head_dim))

    @torch.inference_mode()
    def logits(self, tokens, chunk_size=256):
        """Append [1, T] tokens, bounding prefill score memory by chunk_size * capacity."""
        if tokens.ndim != 2 or tokens.size(0) != 1 or not 0 < tokens.size(1) <= self.capacity - self.position:
            raise ValueError("Expected a single nonempty sequence within remaining cache capacity")
        for chunk in tokens.split(chunk_size, dim=1):
            hidden = self._append(chunk)
        return self.model.readout(self.model.final_norm(hidden[:, -1]))

    def _append(self, tokens):
        start, length = self.position, tokens.size(1)
        end = start + length
        cosine, sine = self.cosine[start:end], self.sine[start:end]
        hidden = self.model.token_embedding(tokens) * self.model.config.input_mult
        masks = {}
        for layer, (keys, values) in zip(self.model.layers, self.layers, strict=True):
            a = layer.attention
            x = layer.attention_norm(hidden)
            q = _rotate(a._split_heads(a.q_proj(x), a.n_heads)[0], cosine, sine)
            keys[:, start:end] = _rotate(a._split_heads(a.k_proj(x), a.n_kv_heads)[0], cosine, sine)
            values[:, start:end] = a._split_heads(a.v_proj(x), a.n_kv_heads)[0]
            window = a.local_window if a.attention_type == "local" else None
            left = max(0, start + 1 - window) if window else 0
            # Flatten the query groups into the time axis for batched GQA matmuls.
            q = q.reshape(a.n_kv_heads, -1, a.head_dim)
            scores = torch.bmm(q, keys[:, left:end].transpose(1, 2))
            scores = scores.view(a.n_heads, length, -1)
            scores.mul_(math.sqrt(a.attn_mult / a.head_dim))
            if length > 1:
                if window not in masks:
                    distance = self.positions[start:end, None] - self.positions[None, left:end]
                    masks[window] = distance < 0 if not window else (distance < 0) | (distance >= window)
                scores.masked_fill_(masks[window], torch.finfo(scores.dtype).min)
            sink = a.sink_logit.to(scores.dtype)[:, None, None].expand(-1, length, 1)
            probs = torch.cat((scores, sink), -1).softmax(-1, dtype=torch.float32).to(q.dtype)
            # A zero-value sink contributes only to the denominator.
            context = torch.bmm(probs[..., :-1].reshape(a.n_kv_heads, -1, end - left), values[:, left:end])
            context = context.view(a.n_heads, length, a.head_dim).transpose(0, 1)
            hidden = hidden + a.o_proj(context.reshape(1, length, a.d_model))
            hidden = hidden + layer.feed_forward(layer.ffn_norm(hidden))
        self.position = end
        return hidden
