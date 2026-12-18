"""Standalone DMTLLM configuration. Ships alongside the weights."""

from transformers import PretrainedConfig


class DMTLLMConfig(PretrainedConfig):
    model_type = "dmtllm"

    def __init__(
        self, vocab_size=128128, hidden_size=3072, intermediate_size=8192,
        num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=32768, local_window=2048,
        attention_pattern=("local", "local", "local", "global"),
        rms_norm_eps=1e-5, input_mult=1.0, attn_mult=1.0, output_scale=0.00625,
        yarn_theta=10000.0, yarn_original_length=4096, yarn_factor=8.0,
        yarn_beta_fast=32.0, yarn_beta_slow=1.0, attention_dropout=0.0,
        use_cache=True, tie_word_embeddings=True, **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        if hidden_size != num_attention_heads * head_dim or num_attention_heads % num_key_value_heads:
            raise ValueError("Inconsistent GQA dimensions")
        if not attention_pattern or set(attention_pattern) - {"local", "global"}:
            raise ValueError("Invalid layer attention pattern")
        if head_dim % 2 or not yarn_beta_fast > yarn_beta_slow > 0 or yarn_factor < 1:
            raise ValueError("Invalid YaRN settings")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.local_window = local_window
        self.attention_pattern = list(attention_pattern)
        self.rms_norm_eps = rms_norm_eps
        self.input_mult = input_mult
        self.attn_mult = attn_mult
        self.output_scale = output_scale
        self.yarn_theta = yarn_theta
        self.yarn_original_length = yarn_original_length
        self.yarn_factor = yarn_factor
        self.yarn_beta_fast = yarn_beta_fast
        self.yarn_beta_slow = yarn_beta_slow
        self.attention_dropout = attention_dropout
        self.use_cache = use_cache
