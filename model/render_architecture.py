"""Render the Korean EXP21 model diagram; requires Matplotlib and a Korean font."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def render(plan_path: Path, output: Path, font_path: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    plan = json.loads(plan_path.read_text())
    family = plan["model"]["family"]
    width, depth = family["target_width"], family["n_layers"]
    head_dim, vocab = family["head_dim"], family["vocab_size"]
    q_heads = width // head_dim
    kv_heads = q_heads // family["query_heads_per_kv_head"]
    kv_width = kv_heads * head_dim
    ffn = width * family["ffn_numerator"] // family["ffn_denominator"]
    pattern = family["pattern"]
    # This layout shows one Local/Local/Local/Global cycle explicitly.
    if pattern != ["local", "local", "local", "global"] or depth % len(pattern):
        raise ValueError("diagram layout requires a repeated Local/Local/Local/Global pattern")
    if family["readout_mode"] != "tied" or family["tied_readout_implementation"] != "output-scaled-v1":
        raise ValueError("diagram layout requires the output-scaled-v1 tied readout")
    if family["dropout"] != 0 or plan["model"]["attention_backend"] != "flex-lse":
        raise ValueError("diagram layout requires dropout=0 and the flex-lse backend")
    parameters = vocab * width + depth * (
        2 * width * width + 2 * width * kv_width + 3 * width * ffn + 2 * width + q_heads
    ) + width
    if parameters != plan["model"]["parameters"]:
        raise ValueError("diagram parameter count differs from the plan")
    repeats = depth // len(pattern)
    width_mult = width / family["base_width"]
    alpha = plan["optimizer"]["output_mult"] / width_mult

    colors = {"ink": "#14243c", "muted": "#516178", "line": "#76859a", "blue": "#2362c5",
              "blue_fill": "#eef4ff", "teal": "#087d78", "teal_fill": "#e9f7f4",
              "purple": "#7550a8", "purple_fill": "#f5f0fb", "plain": "#f6f8fb", "rule": "#dde4ed"}
    if font_path is not None:
        if not all(ord(char) in FT2Font(str(font_path)).get_charmap() for char in "모델구조도"):
            raise ValueError("지정한 글꼴이 한글을 지원하지 않습니다.")
        font_manager.fontManager.addfont(str(font_path))
        font_name = font_manager.FontProperties(fname=font_path).get_name()
    else:
        font_name = None
        for candidate in ("Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
            try:
                available = font_manager.findfont(candidate, fallback_to_default=False)
            except ValueError:
                continue
            if all(ord(char) in FT2Font(available).get_charmap() for char in "모델구조도"):
                font_name = candidate
                break
        if font_name is None:
            raise ValueError("한글 글꼴을 찾지 못했습니다. --font /path/to/NotoSansKR-Regular.ttf 로 지정합니다.")
    # Glyph outlines keep Korean labels intact when the SVG is shared without its font.
    plt.rcParams.update({"font.family": [font_name, "DejaVu Sans"], "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(18, 12))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1800), ylim=(1200, 0))
    ax.axis("off")

    def text(x, y, value, size=12, color="ink", weight="normal", ha="center", **kwargs):
        ax.text(x, y, value, fontsize=size, color=colors.get(color, color), weight=weight,
                ha=ha, va="center", linespacing=1.4, **kwargs)

    def path(points, *, color="line", dashed=False, arrow=True, lw=1.4):
        for i, (start, end) in enumerate(zip(points, points[1:])):
            is_last = i == len(points) - 2
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>" if arrow and is_last else "-",
                                        mutation_scale=12, linewidth=lw, color=colors[color],
                                        linestyle=(0, (4, 3)) if dashed else "solid", shrinkA=0, shrinkB=0))

    def box(x, y, w, h, title, subtitle=None, kind="plain", size=13):
        edge = colors[kind] if kind in {"blue", "teal", "purple"} else colors["rule"]
        fill = colors.get(kind + "_fill", colors["plain"])
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10",
                                   linewidth=1.2, edgecolor=edge, facecolor=fill))
        text(x + w / 2, y + h / 2 - (10 if subtitle else 0), title, size=size, weight="bold")
        if subtitle:
            text(x + w / 2, y + h / 2 + 15, subtitle, size=10.5, color="muted")

    def add(x, y):
        ax.add_patch(Circle((x, y), 17, facecolor="white", edgecolor=colors["line"], linewidth=1.5))
        text(x, y - 1, "+", size=21, color="muted")

    def dot(x, y):
        ax.add_patch(Circle((x, y), 3.2, facecolor=colors["line"], edgecolor="none"))

    text(62, 55, "DMT LLM  /  EXP21", size=26, weight="bold", ha="left")
    text(62, 96, f"파라미터 {parameters:,}개  ·  디코더 {depth}층  ·  은닉 차원 {width:,}  ·  어휘 크기 {vocab:,}",
         size=13, color="muted", ha="left")
    path([(62, 131), (1738, 131)], arrow=False, color="rule")
    for x in (591, 1121):
        path([(x, 165), (x, 1060)], arrow=False, color="rule")
    for x, title, caption in [(62, "01  전체 모델", f"Local {3 * repeats}층 + Global {repeats}층 · 4층 묶음 {repeats}회 반복"),
                               (633, "02  Decoder block", "연산 전 RMSNorm · 잔차 연결 두 개"),
                               (1163, "03  GQA + sink", "어텐션 내부 계산 · flex-lse")]:
        text(x, 167, title, size=14, weight="bold", ha="left")
        text(x, 195, caption, size=10.5, color="muted", ha="left")

    # Full decoder, including the shared embedding/readout parameter.
    cx = 320
    box(155, 225, 330, 49, "입력 토큰 ID", f"[배치, 토큰 수] · 길이 ≤ {family['max_seq_len']:,}")
    path([(cx, 274), (cx, 294)])
    box(155, 294, 330, 66, "토큰 임베딩  W_E", f"{vocab:,} × {width:,} · 입력 Scaling = 1")
    path([(cx, 360), (cx, 397)])
    # The bracket encloses exactly four blocks, not one whole 28-layer block.
    path([(122, 388), (107, 388), (107, 662), (122, 662)], arrow=False, color="blue")
    text(85, 525, f"× {repeats}", size=16, color="blue", weight="bold", rotation=90)
    for i, kind in enumerate(pattern):
        y = 397 + i * 66
        label = "Local" if kind == "local" else "Global"
        subtitle = f"최근 {family['local_window']:,}토큰 · 미래 참조 차단" if kind == "local" else "현재 위치까지의 전체 문맥"
        box(155, y, 330, 54, f"{label} decoder block", subtitle, "blue" if kind == "local" else "teal", size=12)
        if i < len(pattern) - 1:
            path([(cx, y + 54), (cx, y + 66)])
    path([(cx, 649), (cx, 701)])
    box(155, 701, 330, 48, "최종 RMSNorm")
    path([(cx, 749), (cx, 773)])
    box(155, 773, 330, 65, "출력 경로에만 Scaling", f"α = {plan['optimizer']['output_mult']:g} / {width_mult:g} = {alpha:g}", "purple")
    path([(cx, 838), (cx, 862)])
    box(155, 862, 330, 65, "Tied readout", f"logits = (α · h) W_Eᵀ", "purple")
    path([(cx, 927), (cx, 951)])
    box(155, 951, 330, 61, "어휘별 로짓", f"[배치, 토큰 수, {vocab:,}]")
    path([(485, 327), (543, 327), (543, 895), (485, 895)], color="purple", dashed=True)
    text(555, 611, "Tied weights · W_E", size=10, color="purple", rotation=90)
    text(cx, 1041, "학습 목표: 다음 토큰 예측 · 교차 엔트로피", size=10.5, color="muted")

    # Pre-norm block with explicit attention and FFN residual paths.
    bx = 861
    text(bx, 245, f"입력 x  ·  은닉 차원 {width:,}", size=13, weight="bold")
    path([(bx, 266), (bx, 299)])
    dot(bx, 280)
    box(713, 299, 296, 52, "RMSNorm")
    path([(bx, 351), (bx, 382)])
    box(713, 382, 296, 92, "GQA 어텐션 + sink", f"Q {q_heads} / KV {kv_heads}헤드 · 헤드 차원 {head_dim}", "blue", size=12)
    path([(bx, 474), (bx, 515)])
    add(bx, 532)
    path([(bx, 280), (668, 280), (668, 532), (844, 532)])
    text(650, 414, "잔차 연결", size=10, color="muted", rotation=90)
    path([(bx, 549), (bx, 590)])
    dot(bx, 568)
    box(713, 590, 296, 52, "RMSNorm")
    path([(bx, 642), (bx, 674)])
    box(713, 674, 296, 95, "SwiGLU FFN", f"{width:,} → {ffn:,} → {width:,}", "teal")
    text(bx, 754, "SiLU(W_gate x) ⊙ (W_up x) → W_down", size=8.5, color="muted")
    path([(bx, 769), (bx, 835)])
    add(bx, 852)
    path([(bx, 568), (1056, 568), (1056, 852), (878, 852)])
    text(1074, 709, "잔차 연결", size=10, color="muted", rotation=90)
    path([(bx, 869), (bx, 931)])
    text(bx, 956, f"블록 출력  ·  은닉 차원 {width:,}", size=13, weight="bold")
    text(bx, 1023, "모든 선형 변환: 편향 없음 · dropout = 0", size=10.5, color="muted")

    # Q and K receive RoPE; V bypasses it. Gate is per query head.
    gx = 1462
    text(gx, 242, "정규화된 은닉 상태", size=13, weight="bold")
    path([(gx, 260), (gx, 279)], arrow=False)
    for x, title, subtitle in [(1248, "Q 선형 변환", f"{q_heads} × {head_dim}"),
                               (1462, "K 선형 변환", f"{kv_heads} × {head_dim}"),
                               (1676, "V 선형 변환", f"{kv_heads} × {head_dim}")]:
        path([(gx, 279), (x, 279), (x, 305)])
        box(x - 83, 305, 166, 64, title, subtitle, size=11)
    for x in (1248, 1462):
        path([(x, 369), (x, 395)])
        box(x - 83, 395, 166, 48, "RoPE + PI", size=11)
        path([(x, 443), (x, 497)])
    path([(1676, 369), (1676, 497)])
    box(1165, 497, 594, 108, "FlexAttention + GQA", "미래 참조 차단 · Local 2,048토큰 또는 Global 문맥", "blue")
    text(gx, 582, "일반 어텐션 출력 A와 실제 key의 LSE 반환", size=10, color="muted")
    path([(gx, 605), (gx, 694)])
    text(1448, 645, "A", size=12, color="muted", ha="right")
    path([(1220, 605), (1220, 652), (1220, 694)])
    text(1207, 655, "LSE", size=9.5, color="muted", ha="right")
    box(1548, 628, 211, 47, "학습 가능한 sink  s", f"층마다 스칼라 {q_heads}개", "purple", size=11)
    path([(1653, 675), (1653, 694)], color="purple")
    box(1165, 694, 594, 108, "zero-value sink 게이트", "g = exp(−softplus(s − LSE)) = sigmoid(LSE − s)", "purple")
    text(gx, 780, "헤드별 출력 = A ⊙ g · FP32 게이트 · LSE 기울기 유지", size=10, color="muted")
    path([(gx, 802), (gx, 837)])
    box(1241, 837, 442, 66, "헤드 병합 + 출력 선형 변환", f"{q_heads} × {head_dim} → {width:,}")
    path([(gx, 903), (gx, 938)])
    text(gx, 959, f"어텐션 출력  ·  은닉 차원 {width:,}", size=13, weight="bold")
    text(gx, 1014, f"{depth}층 × sink 로짓 {q_heads}개 = 학습 가능한 스칼라 {depth * q_heads}개", size=11, color="purple")
    text(gx, 1040, "sink는 입력 토큰이나 K/V 캐시 항목을 추가하지 않음", size=10.5, color="muted")

    path([(62, 1080), (1738, 1080)], arrow=False, color="rule")
    stages = plan["stages"]
    budgets = "  →  ".join(f"{s['sequence_length'] // 1024}K · {s['requested_tokens'] / 1e9:g}B" for s in stages)
    text(62, 1113, f"EXP21 학습 순서     {budgets}", size=12, weight="bold", ha="left")
    text(62, 1152, "RoPE θ = 10,000 · PI Scaling 1 / 2 / 4 / 8 · 모든 단계에서 Local 범위 2,048토큰 유지",
         size=11, color="muted", ha="left")
    text(1738, 1152, "화살표: 순전파 계산 흐름", size=10, color="muted", ha="right")
    output.parent.mkdir(parents=True, exist_ok=True)
    description = f"EXP21 {depth}층 모델: Local/Global decoder block, Tied readout, 출력 Scaling, GQA와 zero-value sink 게이트."
    fig.savefig(output.with_suffix(".svg"), metadata={"Title": "DMT LLM EXP21 모델 구조도", "Description": description, "Date": None})
    fig.savefig(output.with_suffix(".png"), dpi=180, metadata={"Title": "DMT LLM EXP21 모델 구조도", "Description": description})
    plt.close(fig)
    print(f"Saved {output.with_suffix('.svg')} and {output.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "training/pretraining_exp21_100b_32k_plan.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("architecture_exp21"))
    parser.add_argument("--font", type=Path, help="한글을 지원하는 TTF/OTF 글꼴 파일 경로")
    args = parser.parse_args()
    render(args.plan, args.output, args.font)


if __name__ == "__main__":
    main()
