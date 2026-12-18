"""Portable PyTorch DMTLLM decoder. No training-repository imports."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from .configuration_dmtllm import DMTLLMConfig


def _frequencies(config):
    # Construct on CPU as in the training implementation, even during meta loading.
    dim = config.head_dim
    theta = config.yarn_theta
    base = theta ** -(torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim)
    if config.yarn_factor == 1:
        return base

    def boundary(rotations):
        return dim * math.log(config.yarn_original_length / (2 * math.pi * rotations)) / (2 * math.log(theta))

    low = max(0, math.floor(boundary(config.yarn_beta_fast)))
    high = max(low + 0.001, min(dim - 1, math.ceil(boundary(config.yarn_beta_slow))))
    ramp = ((torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low) / (high - low)).clamp(0, 1)
    return base * (1 - ramp) + (base / config.yarn_factor) * ramp


def _rotate(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.rms_norm_eps

    def forward(self, x):
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight.to(x.dtype)


class DMTLLMAttention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        self.scale = math.sqrt(config.attn_mult / self.dim)
        self.dropout = config.attention_dropout
        kind = config.attention_pattern[index % len(config.attention_pattern)]
        self.window = config.local_window if kind == "local" else None
        width = config.hidden_size
        kv_width = config.num_key_value_heads * self.dim
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.sink_logit = nn.Parameter(torch.zeros(config.num_attention_heads))

    def forward(self, x, cos, sin, mask, cache):
        batch, length, width = x.shape

        def heads(t):
            return t.view(batch, length, -1, self.dim).transpose(1, 2)

        q = _rotate(heads(self.q_proj(x)), cos, sin)
        k = _rotate(heads(self.k_proj(x)), cos, sin)
        v = heads(self.v_proj(x))
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        total = k.shape[-2]
        past = total - length
        # Bound score memory on long prefills. Retain unexpanded heads in the cache.
        left = max(0, past + 1 - self.window) if self.window else 0
        k, v = k[:, :, left:], v[:, :, left:]
        # Match the original decoder's GQA layout in each inference path.
        # Cached decoding folds query groups into time instead of copying KV heads.
        groups = self.groups if cache is not None else 1
        if cache is None:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        kv_heads = k.shape[1]
        positions = torch.arange(total, device=q.device)
        outputs = []
        for start in range(0, length, 256):
            stop = min(start + 256, length)
            end = past + stop
            begin = max(left, past + start + 1 - self.window) if self.window else left
            span = slice(begin - left, end - left)
            query = q[:, :, start:stop].reshape(batch, kv_heads, groups * (stop - start), self.dim)
            scores = (query @ k[:, :, span].transpose(-2, -1)) * self.scale
            scores = scores.view(batch, -1, stop - start, end - begin)
            distance = positions[past + start:end, None] - positions[None, begin:end]
            allowed = distance >= 0
            if self.window:
                allowed &= distance < self.window
            allowed = allowed[None, None]
            if mask is not None:
                allowed = allowed & mask[:, None, None, begin:end].bool()
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
            # Only real QK scores receive the YaRN temperature. Sink values are zero.
            sink = self.sink_logit.to(q.dtype)[None, :, None, None].expand(batch, -1, stop - start, 1)
            probs = torch.cat((scores, sink), -1).softmax(-1, dtype=torch.float32).to(q.dtype)
            real = F.dropout(probs[..., :-1], self.dropout, self.training)
            real = real.reshape(batch, kv_heads, groups * (stop - start), end - begin)
            outputs.append((real @ v[:, :, span]).view(batch, -1, stop - start, self.dim))
        context = torch.cat(outputs, 2).transpose(1, 2).reshape(batch, length, width)
        return self.o_proj(context)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, size = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(width, size, bias=False)
        self.up_proj = nn.Linear(width, size, bias=False)
        self.down_proj = nn.Linear(size, width, bias=False)
        self.dropout = config.attention_dropout

    def forward(self, x):
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(F.dropout(hidden, self.dropout, self.training))


class DMTLLMBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.attention_norm = RMSNorm(config)
        self.attention = DMTLLMAttention(config, index)
        self.ffn_norm = RMSNorm(config)
        self.feed_forward = SwiGLU(config)

    def forward(self, x, cos, sin, mask, cache):
        x = x + self.attention(self.attention_norm(x), cos, sin, mask, cache)
        return x + self.feed_forward(self.ffn_norm(x))


class DMTLLMPreTrainedModel(PreTrainedModel):
    config_class = DMTLLMConfig
    base_model_prefix = "model"
    _no_split_modules = ["DMTLLMBlock"]
    supports_gradient_checkpointing = True
    _supports_cache_class = True
    _can_compile_fullgraph = False


class DMTLLMModel(DMTLLMPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DMTLLMBlock(config, i) for i in range(config.num_hidden_layers))
        self.final_norm = RMSNorm(config)
        self.gradient_checkpointing = False
        # Keep FP32 frequencies independent of model.to(dtype) and HF meta initialization.
        self._inv_freq = _frequencies(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, return_dict=None,
                output_hidden_states=None, output_attentions=False, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide input_ids or inputs_embeds")
        if output_attentions:
            raise NotImplementedError("Chunked attention does not return attention maps")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        checkpointing = self.gradient_checkpointing and self.training
        if checkpointing:
            use_cache = False
        if past_key_values is not None and not isinstance(past_key_values, DynamicCache):
            raise ValueError("Only DynamicCache is supported")
        if past_key_values is not None and not use_cache:
            raise ValueError("Cannot consume past_key_values with use_cache=False")
        cache = past_key_values if past_key_values is not None else (DynamicCache() if use_cache else None)
        past = cache.get_seq_length() if cache is not None else 0
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        x = x * self.config.input_mult
        length = x.shape[1]
        if not length or past + length > self.config.max_position_embeddings:
            raise ValueError("Input outside the configured context window")
        if attention_mask is not None and (attention_mask.ndim != 2 or attention_mask.shape != (x.size(0), past + length)):
            raise ValueError("Expected a 2D padding mask covering past and new tokens")
        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(past, past + length, device=x.device)[None]
            else:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -length:]
        if self._inv_freq.device != x.device:
            self._inv_freq = self._inv_freq.to(x.device)
        angles = position_ids[:, None, :, None].float() * self._inv_freq
        factor = 1.0 + 0.1 * math.log(self.config.yarn_factor)
        cos, sin = (angles.cos() * factor).to(x.dtype), (angles.sin() * factor).to(x.dtype)
        history = () if output_hidden_states else None
        for layer in self.layers:
            if history is not None:
                history += (x,)
            if checkpointing:
                x = self._gradient_checkpointing_func(layer.__call__, x, cos, sin, attention_mask, None)
            else:
                x = layer(x, cos, sin, attention_mask, cache)
        x = self.final_norm(x)
        out = BaseModelOutputWithPast(last_hidden_state=x, past_key_values=cache,
                                      hidden_states=history + (x,) if history is not None else None)
        return out if (self.config.return_dict if return_dict is None else return_dict) else out.to_tuple()


class DMTLLMForCausalLM(DMTLLMPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = DMTLLMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                return_dict=None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                         return_dict=True, **kwargs)
        index = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # Apply the μP multiplier before the linear projection, never to the shared weight.
        logits = self.lm_head(out.last_hidden_state[:, index, :] * self.config.output_scale)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        result = CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out.past_key_values,
                                        hidden_states=out.hidden_states)
        return result if (self.config.return_dict if return_dict is None else return_dict) else result.to_tuple()
