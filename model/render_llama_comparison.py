"""Render a sourced Llama 3.2 3B / EXP21 comparison in Korean."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def render(output: Path, font: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch

    plan = json.loads((ROOT / "training/pretraining_exp21_100b_32k_plan.json").read_text())
    family = plan["model"]["family"]
    reference = json.loads((ROOT / "configs/exp21_pretraining_100b_reference.json").read_text())
    if (family["n_layers"], family["target_width"], family["head_dim"], family["pattern"],
            family["readout_mode"], family["tied_readout_implementation"]) != (
            28, 3072, 128, ["local", "local", "local", "global"], "tied", "output-scaled-v1"):
        raise ValueError("The comparison text must be reviewed after model architecture changes.")
    heads = family["target_width"] // family["head_dim"]
    kv_heads = heads // family["query_heads_per_kv_head"]
    width_mult = family["target_width"] / family["base_width"]
    output_scale = reference["output_mult"] / width_mult
    if font is not None:
        font_manager.fontManager.addfont(str(font))
        font_name = font_manager.FontProperties(fname=font).get_name()
    else:
        font_name = None
        for candidate in ("Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
            try:
                font_manager.findfont(candidate, fallback_to_default=False)
            except ValueError:
                continue
            font_name = candidate
            break
        if font_name is None:
            raise ValueError("한글 글꼴을 --font /path/to/NotoSansKR-Regular.ttf 로 지정합니다.")
    plt.rcParams.update({"font.family": [font_name, "DejaVu Sans"], "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(18, 14.9))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1800), ylim=(1490, 0))
    ax.axis("off")
    c = {"ink": "#14243c", "muted": "#516178", "rule": "#dde4ed", "pale": "#f5f7fa",
         "blue": "#2362c5", "blue_fill": "#eef4ff", "teal": "#087d78", "teal_fill": "#e9f7f4",
         "purple": "#7550a8"}

    def text(x, y, s, size=12, color="ink", weight="normal", ha="left"):
        return ax.text(x, y, s, fontsize=size, color=c[color], weight=weight, ha=ha,
                       va="center", linespacing=1.45)

    def rule(y):
        ax.plot([64, 1736], [y, y], color=c["rule"], lw=1)

    def panel(x, y, w, h, fill, stroke=None, radius=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                   facecolor=c[fill], edgecolor=c[stroke] if stroke else "none", linewidth=1))

    def category(y, number, title, sources):
        text(70, y, number, size=11, color="muted")
        text(70, y + 30, title, size=13, weight="bold")
        text(70, y + 60, sources, size=10, color="muted")

    text(64, 57, "Llama 기반, EXP21에서 바뀐 점", size=27, weight="bold")
    text(64, 101, "비교 기준: Llama 3.2 3B Base 원본 모델  ↔  DMT LLM EXP21 설계", size=13, color="muted")

    panel(64, 141, 1672, 123, "pale")
    text(87, 169, "공통 Llama-style 골격", size=13, weight="bold")
    text(87, 205, "약 3.21B  ·  28 layers  ·  hidden 3,072  ·  FFN 8,192  ·  GQA Q/KV 24/8  ·  head dim 128", size=13)
    text(87, 240, "Pre-RMSNorm  ·  SwiGLU  ·  RoPE  ·  Tied embedding / readout  ·  bias-free projections", size=12, color="muted")

    text(70, 296, "구조·출력 계산", size=13, color="purple", weight="bold")
    text(353, 330, "Llama 3.2 3B", size=19, color="blue", weight="bold")
    text(1015, 330, "DMTLLM", size=19, color="teal", weight="bold")
    panel(987, 351, 749, 585, "teal_fill", radius=10)
    rule(352)

    category(379, "01", "Attention 범위", "[S2, S3, S4]")
    text(353, 384, "Global decoder block × 28", size=14, weight="bold")
    for i in range(4):
        panel(353 + i * 69, 417, 55, 38, "blue_fill", "blue", radius=6)
        text(380.5 + i * 69, 436, "G", size=12, color="blue", ha="center")
    text(641, 436, "…", size=16, color="muted")
    text(353, 482, "28층 모두 현재 위치까지 전체 문맥 참조", size=11, color="muted")
    text(1015, 384, "[Local, Local, Local, Global] × 7", size=14, weight="bold")
    for i, label in enumerate(("L", "L", "L", "G")):
        color = "teal" if label == "L" else "blue"
        panel(1015 + i * 69, 417, 55, 38, color + "_fill", color, radius=6)
        text(1042.5 + i * 69, 436, label, size=12, color=color, ha="center")
    text(1308, 436, "× 7", size=12, color="teal")
    text(1015, 482, f"Local 21층 + Global 7층 · Local window {family['local_window']:,}", size=11, color="muted")
    rule(510)

    category(532, "02", "Attention sink", "[S3, S4]")
    text(353, 545, "일반 attention softmax", size=14, weight="bold")
    text(353, 581, "별도 learnable zero-value sink 없음", size=11, color="muted")
    text(1015, 540, "learnable zero-value sink", size=14, weight="bold")
    text(1015, 576, f"Query head마다 logit 1개 · 총 {family['n_layers'] * heads}개", size=11)
    text(1015, 612, "flex-lse · FP32 gate · LSE gradient 유지", size=10.5, color="muted")
    rule(642)

    category(664, "03", "Readout / μP", "[S3, S5]")
    text(353, 676, "기본 Tied readout", size=14, weight="bold")
    text(353, 714, "logits = h W_Eᵀ", size=13, color="blue")
    text(353, 751, "공개 TiedLinear의 출력 계산 기준", size=10.5, color="muted")
    text(1015, 676, "Tied readout + μP 출력 Scaling", size=14, weight="bold")
    text(1015, 714, f"logits = (α · h) W_Eᵀ   ·   α = {reference['output_mult']:g} / {width_mult:g} = {output_scale:g}", size=12, color="teal")
    text(1015, 751, "입력 Scaling = 1 · μP optimizer / proxy 튜닝 적용", size=10.5, color="muted")
    rule(790)

    category(811, "04", "RoPE / Context", "[S1, S2, S6]")
    text(353, 826, "RoPE θ = 500,000", size=14, weight="bold")
    text(353, 862, "주파수별 Llama3 RoPE Scaling", size=11)
    text(353, 902, "공개 최대 context 128K (131,072)", size=11, color="muted")
    text(1015, 826, f"RoPE θ = {family['rope_theta']:,} · linear PI", size=14, weight="bold")
    text(1015, 862, "PI Scaling 1 / 2 / 4 / 8", size=11)
    text(1015, 902, "4K → 8K → 16K → 32K 확장 목표", size=11, color="muted")
    rule(936)

    text(70, 966, "학습·지원 목표", size=13, color="purple", weight="bold")
    panel(987, 990, 749, 281, "teal_fill", radius=10)
    rule(990)
    category(1009, "05", "학습 시작점", "[S1]")
    text(353, 1023, "Pruning + distillation", size=14, weight="bold")
    text(353, 1059, "Pruning 후 큰 모델의 teacher logits 활용", size=11, color="muted")
    text(1015, 1023, "새 초기화 · next-token cross entropy", size=14, weight="bold")
    text(1015, 1059, f"Teacher 없이 모델·Adam 새로 시작 · {plan['budget']['requested_tokens'] / 1e9:g}B 학습 계획", size=11, color="muted")
    text(1015, 1095, "작은 proxy에서 선택한 μP 하이퍼파라미터 적용", size=10.5, color="muted")
    rule(1124)

    category(1145, "06", "Tokenizer / 언어", "[S1, S2]")
    text(353, 1161, "어휘 128,256", size=14, weight="bold")
    text(353, 1197, "공식 지원 8개 언어", size=11)
    text(353, 1233, "학습된 언어 범위는 공식 지원 목록보다 넓음", size=10.5, color="muted")
    text(1015, 1161, f"독자 tokenizer · 어휘 {family['vocab_size']:,}", size=14, weight="bold")
    text(1015, 1197, "NFC byte-level BPE", size=11)
    text(1015, 1233, "한국어 포함 15개 언어 + 코드 지원 목표", size=10.5, color="muted")
    rule(1271)

    text(64, 1315, "핵심 변경: Hybrid Attention + zero-value sink + μP Scaling + 단계별 PI", size=14, weight="bold")
    text(64, 1356, "구조·학습 설계 비교이며 성능 우위를 뜻하지 않습니다. EXP21의 32K·15개 언어는 검증할 목표입니다.", size=11, color="muted")
    text(64, 1402, "[S1] Meta Llama 3.2 model card · github.com/meta-llama/llama-models", size=10, color="muted")
    text(64, 1432, "[S2–S6] Meta-PyTorch torchtune · github.com/meta-pytorch/torchtune · 상세 근거: LLAMA_COMPARISON.md", size=10, color="muted")
    text(1736, 1460, "공식 자료 확인: 2026-10-22", size=10, color="muted", ha="right")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Title": "Llama 3.2 3B와 DMT EXP21 비교", "Description": "공통 골격과 Hybrid Attention, zero-value sink, μP 출력 Scaling, PI 및 학습 목표 차이를 비교합니다."}
    fig.savefig(output.with_suffix(".svg"), metadata={**metadata, "Date": None})
    fig.savefig(output.with_suffix(".png"), dpi=180, metadata=metadata)
    plt.close(fig)
    print(f"Saved {output.with_suffix('.svg')} and {output.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="한글을 지원하는 TTF/OTF 글꼴 파일")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("llama_comparison_exp21"))
    args = parser.parse_args()
    render(args.output, args.font)


if __name__ == "__main__":
    main()
