"""Create a tiny standalone native export for conversion tests."""

from types import SimpleNamespace

from mup import set_base_shapes
from tokenizers import Tokenizer, models, pre_tokenizers

from hparam_search.config import WidthFamily
from hparam_search.mup_utils import write_base_shapes
from model.decoder import TrainingDecoderLM
from model.yarn import yarn_parameters
from training.long_document_audit import file_hash
from training.yarn_export import export_stage


def fixture(root):
    family = WidthFamily(vocab_size=64, n_layers=2, head_dim=16, query_heads_per_kv_head=2,
                         pattern=("local", "global"), max_seq_len=128, local_window=8,
                         base_width=96, delta_width=192, target_width=192, proxy_widths=(96,))
    bsh = write_base_shapes(family, root / "test.bsh")
    model = set_base_shapes(TrainingDecoderLM(family.shape(192, zero_query=False)), str(bsh))
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "안녕": 2, "[EOS]": 3,
                                     **{str(i): i + 4 for i in range(10)}}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = root / "tokenizer.json"
    tok.save(str(path))
    _, factor = yarn_parameters(dim=16, theta=10000, original_context_length=32, factor=4)
    stage = dict(name="extend32k", sequence_length=128,
                 rope=dict(type="yarn", position_scale=4, attention_factor=factor, beta_fast=32,
                           beta_slow=1, sink_temperature_policy="scale-real-qk-only"))
    ref = SimpleNamespace(width=192, base_shapes=bsh, init_mult=1., input_mult=1., attn_mult=1.,
                          output_mult=1., attention_backend="reference", loss_chunk_tokens=4)
    export_stage(model, stage, 8, root / "base", family=family, reference=ref, run_identity="fixture",
                 tokenizer=dict(path=str(path), sha256=file_hash(path), end_of_text_id=3), precision="fp32")
