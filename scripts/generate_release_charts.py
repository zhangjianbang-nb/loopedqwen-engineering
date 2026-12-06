"""Generate large-type, blog-native 2x Retina charts (1060px canvas, SVG + PNG)
for Looped Qwen3.8-27B.

Optimized for direct inline readability at ~1040px width (zero squinting, 15px–20px
labels, stacked full-width panels instead of cramped side-by-side dashboards) plus
crisp 2x Retina zoom when clicked.
"""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/charts"
OUT.mkdir(parents=True, exist_ok=True)

W = 1060
BG = "#0B1120"
PANEL = "#111A2E"
PANEL_ALT = "#16223B"
BORDER = "#28395E"
GRID = "#1E2D4D"

TEXT = "#F8FAFC"
LIGHT = "#E2E8F0"
LABEL_SUB = "#CBD5E1"

C_STOCK_BAR = "#475569"
C_STOCK_TXT = "#E2E8F0"
C_T2 = "#38BDF8"
C_T3 = "#A78BFA"
C_INK = "#FBBF24"
C_GREEN = "#34D399"
C_CORAL = "#FB7185"

FONT_SANS = "SF Pro Display, Inter, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, JetBrains Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_svg_to_png(svg_text: str, stem: str, zoom: float = 2.0) -> Path:
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    svg_path.write_text(svg_text)
    subprocess.run(
        ["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)],
        check=True,
    )
    print(f"rendered {png_path} ({png_path.stat().st_size // 1024} KB)")
    return png_path


def svg_shell(h: int, kicker: str, title: str, subtitle: str, body: str, footer: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1D"/>
      <stop offset="55%" stop-color="#0E172B"/>
      <stop offset="100%" stop-color="#091020"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="18%" cy="0%" r="58%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.13"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="t2Grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="t2Vert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="t3Grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_T2}"/>
    </marker>
    <marker id="arrowViolet" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_T3}"/>
    </marker>
  </defs>

  <rect width="{W}" height="{h}" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{h}" fill="url(#topGlow)"/>

  <!-- Header -->
  <rect x="36" y="32" width="11" height="11" rx="3" fill="{C_T2}"/>
  <text x="56" y="42" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.4" fill="{C_T2}">{esc(kicker)}</text>
  <text x="36" y="80" font-family="{FONT_SANS}" font-size="29" font-weight="800" fill="{TEXT}" letter-spacing="-0.4">{esc(title)}</text>
  <text x="36" y="109" font-family="{FONT_SANS}" font-size="16" font-weight="400" fill="{LABEL_SUB}">{esc(subtitle)}</text>
  <line x1="36" y1="127" x2="{W - 36}" y2="127" stroke="{BORDER}" stroke-width="1"/>

  {body}

  <!-- Footer -->
  <line x1="36" y1="{h - 44}" x2="{W - 36}" y2="{h - 44}" stroke="{BORDER}" stroke-width="1"/>
  <text x="36" y="{h - 19}" font-family="{FONT_SANS}" font-size="13" fill="{LABEL_SUB}">{esc(footer)}</text>
  <text x="{W - 36}" y="{h - 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="{C_T2}">huggingface.co/sliderforthewin/Looped-Qwen3.8-27B</text>
</svg>
"""


# ════════════════════════════════════════════════════════════════════════════
# CHART 1: LARGE-TYPE BENCHMARK SCORECARD (1060 × 960)
# ════════════════════════════════════════════════════════════════════════════
def chart_01_hero_benchmarks() -> None:
    H = 960
    parts = []

    ly = 156
    legend = [
        (36, C_STOCK_BAR, TEXT, "Stock Qwen3.8-27B"),
        (238, "url(#t2Grad)", TEXT, "Looped (2 passes)"),
        (434, "url(#t3Grad)", TEXT, "Looped (3 passes)"),
        (630, "url(#greenGrad)", C_GREEN, "3p + LoopCD"),
        (798, C_INK, C_INK, "Inkling-2-Mini (baseline)"),
    ]
    for lx, fill, tc, label in legend:
        stroke = ' stroke="#94A3B8" stroke-width="1"' if fill == C_STOCK_BAR else ""
        parts.append(f'<rect x="{lx}" y="{ly-12}" width="17" height="15" rx="4" fill="{fill}"{stroke}/>')
        parts.append(f'<text x="{lx+24}" y="{ly+1}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{tc}">{esc(label)}</text>')

    px, py, pw, ph = 36, 178, 988, 678
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    col_bench = 58
    bar_x = 276
    bar_w = 276
    col_ink = 646
    col_tok = 760
    col_delta = 906

    hy = py + 34
    parts.append(f'<text x="{col_bench}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_T2}">BENCHMARK</text>')
    parts.append(f'<text x="{bar_x}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_T2}">ACCURACY (65%–100%)</text>')
    parts.append(f'<text x="{col_ink}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_INK}">INKLING</text>')
    parts.append(f'<text x="{col_tok}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_GREEN}">AVG TOKENS</text>')
    parts.append(f'<text x="{col_delta + 49}" y="{hy}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{TEXT}">GAIN</text>')
    parts.append(f'<line x1="{px+18}" y1="{hy+14}" x2="{px+pw-18}" y2="{hy+14}" stroke="{BORDER}" stroke-width="1.2"/>')

    vmin, vmax = 65.0, 100.0

    def w_for(val: float) -> float:
        return max(12.0, (val - vmin) / (vmax - vmin) * bar_w)

    for tick in [70, 80, 90, 100]:
        gx = bar_x + w_for(tick)
        parts.append(f'<line x1="{gx:.1f}" y1="{hy+16}" x2="{gx:.1f}" y2="{py+ph-28}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py+ph-9}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{LABEL_SUB}">{tick}%</text>')

    rows = [
        ("LiveCodeBench v6", "Coding · 175 probs", 72.6, 78.9, 3, "82.3%", "23.2k tok", "31.6k → 15.1k", "v3.1 64k: 85.0%", "+6.3 pts", True),
        ("AIME 2024", "Math · 30 probs", 93.3, 96.7, 2, "—", "", "20.2k → 9.5k", "-53% tok", "+3.4 pts", True),
        ("AIME 2025", "Math · 30 probs", 90.0, 90.0, 4, "96.7%", "17.2k tok", "19.6k → 10.0k", "-49% tok (3p+CD)", "Ties @ ½t", True),
        ("MBPP+ Direct", "No-think · 378 probs", 77.5, 79.6, 2, "77.8%", "395 tok", "108 → 93 tok", "4.2× < Ink", "+2.1 pts", True),
        ("HumanEval+ Direct", "No-think · 164 probs", 79.9, 81.7, 2, "82.9%", "562 tok", "255 → 254", "2.2× < Ink", "+1.8 pts", True),
        ("HumanEval+ Think", "CoT code · 164 probs", 81.7, 82.9, 3, "90.2%", "med. effort", "1,878 → 640", "-66% tok", "+1.2 pts", True),
        ("MMLU-Pro", "Knowledge · 500 probs", 82.2, 83.2, 3, "—", "", "4,968 → 1,580", "3p+CD: 89.3%*", "+1.0 pt", True),
        ("GPQA Diamond", "PhD science · 198", 86.9, 82.3, 3, "86.6%", "10.4k tok", "18.7k → 4.9k", "24k: ties 80.8%", "-4.6 pts*", False),
    ]

    for idx, (name, cat, b_acc, l_acc, passes, ink_main, ink_sub, tok_ch, tok_pct, delta_s, is_pos) in enumerate(rows):
        ry = hy + 46 + idx * 74
        if idx > 0:
            parts.append(f'<line x1="{px+18}" y1="{ry-21}" x2="{px+pw-18}" y2="{ry-21}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{col_bench}" y="{ry+6}" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{col_bench}" y="{ry+27}" font-family="{FONT_SANS}" font-size="13.5" fill="{LABEL_SUB}">{esc(cat)}</text>')

        wb = w_for(b_acc)
        wl = w_for(l_acc)
        parts.append(f'<rect x="{bar_x}" y="{ry-9}" width="{wb:.1f}" height="16" rx="4" fill="{C_STOCK_BAR}"/>')
        parts.append(f'<text x="{bar_x + wb + 8:.1f}" y="{ry+4}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{C_STOCK_TXT}">{b_acc:.1f}%</text>')

        bar_fill = "url(#greenGrad)" if passes == 4 else ("url(#t3Grad)" if passes == 3 else "url(#t2Grad)")
        txt_col = C_GREEN if passes == 4 else (C_T3 if passes == 3 else C_T2)
        pass_tag = " (3p+CD)" if passes == 4 else (" (3p)" if passes == 3 else "")
        parts.append(f'<rect x="{bar_x}" y="{ry+11}" width="{wl:.1f}" height="18" rx="4" fill="{bar_fill}"/>')
        parts.append(f'<text x="{bar_x + wl + 8:.1f}" y="{ry+25}" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{txt_col}">{l_acc:.1f}%{pass_tag}</text>')

        if ink_sub:
            parts.append(f'<text x="{col_ink}" y="{ry+6}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_INK}">{esc(ink_main)}</text>')
            parts.append(f'<text x="{col_ink}" y="{ry+25}" font-family="{FONT_MONO}" font-size="12.5" fill="{LABEL_SUB}">{esc(ink_sub)}</text>')
        else:
            parts.append(f'<text x="{col_ink}" y="{ry+16}" font-family="{FONT_MONO}" font-size="15" fill="{LABEL_SUB}">—</text>')

        parts.append(f'<text x="{col_tok}" y="{ry+6}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{LIGHT}">{esc(tok_ch)}</text>')
        sub_tok_col = C_GREEN if ("-" in tok_pct or "<" in tok_pct or "85.0" in tok_pct or "89.3" in tok_pct) else C_T2
        parts.append(f'<text x="{col_tok}" y="{ry+25}" font-family="{FONT_MONO}" font-size="13" font-weight="700" fill="{sub_tok_col}">{esc(tok_pct)}</text>')

        p_bg = "#063E31" if is_pos else "#2C1424"
        p_bd = C_GREEN if is_pos else C_CORAL
        p_fg = C_GREEN if is_pos else C_CORAL
        parts.append(f'<rect x="{col_delta}" y="{ry-6}" width="98" height="36" rx="8" fill="{p_bg}" stroke="{p_bd}" stroke-opacity="0.7" stroke-width="1.3"/>')
        parts.append(f'<text x="{col_delta + 49}" y="{ry+17}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{p_fg}">{esc(delta_s)}</text>')

    parts.append(f'<rect x="36" y="868" width="988" height="36" rx="8" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="54" y="891" font-family="{FONT_SANS}" font-size="13.5" fill="{LIGHT}">*Update: LoopCD-Hidden (0 extra FLOPs) lifts 24k LiveCodeBench +22.5 pts vs Stock, MMLU-Pro (150) to 89.3%, and HumanEvalFix to 97.0%.</text>')

    svg = svg_shell(
        H,
        kicker="LOOPING RETROFIT ON FROZEN QWEN3.8-27B",
        title="0.23% Adapter (240 MB): Higher Accuracy, Half the Tokens",
        subtitle="Official 80k EvalScope & EvalPlus suites vs. Stock Qwen3.8-27B and Inkling-2-Mini.",
        body="\n".join(parts),
        footer="Click chart to view full-resolution PNG  ·  Apache 2.0 weights & plugins",
    )
    render_svg_to_png(svg, "01_hero_benchmark_comparison")


# ════════════════════════════════════════════════════════════════════════════
# CHART 2: STACKED FULL-WIDTH SPEED & TOKEN EFFICIENCY (1060 × 940)
# ════════════════════════════════════════════════════════════════════════════
def chart_02_speed_latency() -> None:
    H = 940
    parts = []

    ly = 156
    parts.append(f'<rect x="36" y="{ly-12}" width="17" height="15" rx="4" fill="{C_STOCK_BAR}" stroke="#94A3B8" stroke-width="1"/>')
    parts.append(f'<text x="61" y="{ly+1}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{TEXT}">Stock Qwen3.8-27B (1 pass)</text>')
    parts.append(f'<rect x="308" y="{ly-12}" width="17" height="15" rx="4" fill="{C_T2}"/>')
    parts.append(f'<text x="333" y="{ly+1}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{TEXT}">Looped Qwen3.8-27B (2 passes + calibrated MTP head)</text>')

    # Top full-width panel: Output token reduction
    px, py, pw, ph = 36, 178, 988, 382
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+26}" y="{py+34}" font-family="{FONT_SANS}" font-size="21" font-weight="700" fill="{TEXT}">1. Latent Passes Cut &lt;think&gt; Tokens by 53%–69%</text>')
    parts.append(f'<text x="{px+26}" y="{py+57}" font-family="{FONT_SANS}" font-size="14.5" fill="{LABEL_SUB}">Mean output tokens per problem on official 80k &amp; coding suites</text>')

    tok_rows = [
        ("MMLU-Pro (500)", 4968, 1542, "-69% tokens"),
        ("HumanEval+ Think", 1878, 642, "-66% tokens"),
        ("MBPP+ Think", 2254, 810, "-64% tokens"),
        ("LiveCodeBench v6", 31566, 13147, "-58% tokens"),
        ("AIME 2024", 20184, 9526, "-53% tokens"),
    ]

    bar_x = 278
    bar_max_w = 450
    badge_x = 874
    for idx, (name, t1_tok, t2_tok, badge) in enumerate(tok_rows):
        ry = py + 92 + idx * 58
        if idx > 0:
            parts.append(f'<line x1="{px+22}" y1="{ry-12}" x2="{px+pw-22}" y2="{ry-12}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{px+26}" y="{ry+21}" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TEXT}">{esc(name)}</text>')

        w1 = bar_max_w
        w2 = max(18.0, bar_max_w * (t2_tok / t1_tok))
        parts.append(f'<rect x="{bar_x}" y="{ry}" width="{w1:.1f}" height="15" rx="4" fill="{C_STOCK_BAR}"/>')
        parts.append(f'<text x="{bar_x + w1 + 10:.1f}" y="{ry+13}" font-family="{FONT_MONO}" font-size="14" font-weight="600" fill="{C_STOCK_TXT}">{t1_tok:,} tok</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry+19}" width="{w2:.1f}" height="17" rx="4" fill="url(#greenGrad)"/>')
        parts.append(f'<text x="{bar_x + w2 + 10:.1f}" y="{ry+33}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_GREEN}">{t2_tok:,} tok</text>')

        parts.append(f'<rect x="{badge_x}" y="{ry+2}" width="126" height="32" rx="16" fill="#063E31" stroke="{C_GREEN}" stroke-opacity="0.7" stroke-width="1.2"/>')
        parts.append(f'<text x="{badge_x+63}" y="{ry+23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C_GREEN}">{esc(badge)}</text>')

    # Bottom full-width panel: Throughput & wall-clock
    by0, bh0 = 578, 300
    parts.append(f'<rect x="{px}" y="{by0}" width="{pw}" height="{bh0}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+26}" y="{by0+34}" font-family="{FONT_SANS}" font-size="21" font-weight="700" fill="{TEXT}">2. Calibrated MTP Keeps Streaming at 99% Speed — Finishing 3.7× Faster</text>')
    parts.append(f'<text x="{px+26}" y="{by0+57}" font-family="{FONT_SANS}" font-size="14.5" fill="{LABEL_SUB}">3.57 accepted draft tokens/step absorbs the extra pass; half the tokens wins wall-clock</text>')

    speed_rows = [
        ("M5 Max Decode Speed", "Single-stream (B=1)", 37.1, 36.7, "tok/s", "99% speed"),
        ("Full 10-Suite H200 Eval", "2,321 public problems", 232.9, 62.2, "min", "3.7× faster"),
        ("M5 Max Math Latency", "GSM8K CoT per problem", 10.7, 5.5, "sec", "1.9× faster"),
    ]

    for idx, (name, sub, v1, v2, unit, badge) in enumerate(speed_rows):
        ry = by0 + 94 + idx * 68
        if idx > 0:
            parts.append(f'<line x1="{px+22}" y1="{ry-14}" x2="{px+pw-22}" y2="{ry-14}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{px+26}" y="{ry+14}" font-family="{FONT_SANS}" font-size="16.5" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{px+26}" y="{ry+34}" font-family="{FONT_SANS}" font-size="13.5" fill="{LABEL_SUB}">{esc(sub)}</text>')

        w1 = bar_max_w
        w2 = max(18.0, bar_max_w * (v2 / v1))
        parts.append(f'<rect x="{bar_x}" y="{ry}" width="{w1:.1f}" height="15" rx="4" fill="{C_STOCK_BAR}"/>')
        parts.append(f'<text x="{bar_x + w1 + 10:.1f}" y="{ry+13}" font-family="{FONT_MONO}" font-size="14" font-weight="600" fill="{C_STOCK_TXT}">{v1:.1f} {unit}</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry+19}" width="{w2:.1f}" height="17" rx="4" fill="url(#t2Grad)"/>')
        parts.append(f'<text x="{bar_x + w2 + 10:.1f}" y="{ry+33}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_T2}">{v2:.1f} {unit}</text>')

        parts.append(f'<rect x="{badge_x}" y="{ry+2}" width="126" height="32" rx="16" fill="#0B2A3E" stroke="{C_T2}" stroke-opacity="0.7" stroke-width="1.2"/>')
        parts.append(f'<text x="{badge_x+63}" y="{ry+23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C_T2}">{esc(badge)}</text>')

    svg = svg_shell(
        H,
        kicker="LATENT DEPTH + SPECULATIVE DECODING",
        title="Why Looping Middle Layers Runs 3.7× Faster End-to-End",
        subtitle="Calibrated MTP preserves tokens/sec while latent passes halve output length.",
        body="\n".join(parts),
        footer="Measured on NVIDIA H200 (vLLM, 2,321 problems) and Apple M5 Max (mlx-serve, B=1)",
    )
    render_svg_to_png(svg, "02_speed_and_latency_breakthrough")


# ════════════════════════════════════════════════════════════════════════════
# CHART 3: STACKED RUNTIME DEPTH KNOB + V3.1 RECOVERY (1060 × 900)
# ════════════════════════════════════════════════════════════════════════════
def chart_03_depth_efficiency() -> None:
    H = 900
    parts = []

    px, py, pw, ph = 36, 150, 988, 376
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+26}" y="{py+36}" font-family="{FONT_SANS}" font-size="21" font-weight="700" fill="{TEXT}">Runtime Depth Knob: Turning Passes from 1 → 2 → 3 on LiveCodeBench v6</text>')
    parts.append(f'<text x="{px+26}" y="{py+60}" font-family="{FONT_SANS}" font-size="15" fill="{LABEL_SUB}">Same 240 MB checkpoint — set LOOPED_QWEN38_NUM_PASSES=3 at launch for hard code</text>')

    gx0, gy0, gw, gh = 96, py + 98, 520, 214
    y_min, y_max = 70.0, 86.5

    def gy(v: float) -> float:
        return gy0 + gh - (v - y_min) / (y_max - y_min) * gh

    for v in [70, 75, 80, 85]:
        yy = gy(v)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx0-12}" y="{yy+5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="13.5" fill="{LABEL_SUB}">{v}%</text>')

    y_ink = gy(82.3)
    parts.append(f'<line x1="{gx0}" y1="{y_ink:.1f}" x2="{gx0+gw}" y2="{y_ink:.1f}" stroke="{C_INK}" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{gx0+12}" y="{y_ink-9:.1f}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C_INK}">Inkling-2-Mini (3p MoE): 82.3% (23.2k tok)</text>')

    pts = [
        (gx0 + 70, 72.6, "1 Pass (Stock)", "31.6k tok", C_STOCK_TXT, ""),
        (gx0 + gw / 2, 73.1, "2 Passes", "13.1k tok", C_T2, "-58% tok"),
        (gx0 + gw - 70, 78.9, "3 Passes", "15.1k tok", C_T3, "+6.3 pts (-52% tok)"),
    ]
    area_d = f"M {pts[0][0]:.1f},{gy(pts[0][1]):.1f} L {pts[1][0]:.1f},{gy(pts[1][1]):.1f} L {pts[2][0]:.1f},{gy(pts[2][1]):.1f} L {pts[2][0]:.1f},{gy0+gh:.1f} L {pts[0][0]:.1f},{gy0+gh:.1f} Z"
    parts.append(f'<path d="{area_d}" fill="{C_T3}" fill-opacity="0.13"/>')
    parts.append(f'<line x1="{pts[0][0]:.1f}" y1="{gy(pts[0][1]):.1f}" x2="{pts[1][0]:.1f}" y2="{gy(pts[1][1]):.1f}" stroke="{C_T2}" stroke-width="4.5" stroke-linecap="round"/>')
    parts.append(f'<line x1="{pts[1][0]:.1f}" y1="{gy(pts[1][1]):.1f}" x2="{pts[2][0]:.1f}" y2="{gy(pts[2][1]):.1f}" stroke="{C_T3}" stroke-width="4.5" stroke-linecap="round"/>')

    for px_pt, val, lbl, frac, col, delta in pts:
        py_pt = gy(val)
        parts.append(f'<circle cx="{px_pt:.1f}" cy="{py_pt:.1f}" r="11" fill="{col}" stroke="{BG}" stroke-width="3.5"/>')
        parts.append(f'<text x="{px_pt:.1f}" y="{py_pt-15:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="17" font-weight="800" fill="{col}">{val:.1f}%</text>')
        if delta:
            parts.append(f'<text x="{px_pt:.1f}" y="{py_pt-33:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_GREEN}">{esc(delta)}</text>')
        parts.append(f'<text x="{px_pt:.1f}" y="{gy0+gh+24}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15" font-weight="700" fill="{TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{px_pt:.1f}" y="{gy0+gh+44}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{LABEL_SUB}">{esc(frac)}</text>')

    # Side callout card inside top panel
    cx, cy, cw, ch = 650, py + 86, 350, 264
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="12" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="{cx+22}" y="{cy+30}" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1" fill="{TEXT}">THREE RUNTIME GEARS</text>')

    gears = [
        ("3p + LoopCD", C_GREEN, "New default: 90% AIME 25,", "+22.5 pts LCB @ 24k (0 FLOPs)."),
        ("2 Passes", C_T2, "Fast / low-RAM: 96.7% AIME 24,", "99% streaming tok/s."),
        ("1 Pass", C_STOCK_TXT, "Exact frozen Qwen3.8-27B", "fallback anytime."),
    ]
    for idx, (tag, col, l1, l2) in enumerate(gears):
        gy_l = cy + 66 + idx * 66
        parts.append(f'<rect x="{cx+18}" y="{gy_l-16}" width="108" height="26" rx="6" fill="{PANEL}" stroke="{col}" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx+72}" y="{gy_l+2}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{col}">{esc(tag)}</text>')
        parts.append(f'<text x="{cx+136}" y="{gy_l-2}" font-family="{FONT_SANS}" font-size="13.5" font-weight="600" fill="{LIGHT}">{esc(l1)}</text>')
        parts.append(f'<text x="{cx+136}" y="{gy_l+17}" font-family="{FONT_SANS}" font-size="13" fill="{LABEL_SUB}">{esc(l2)}</text>')

    # Bottom full-width panel: v3.1 Stop-Guard + LoopCD recovery
    by0, bh0 = 544, 294
    parts.append(f'<rect x="{px}" y="{by0}" width="{pw}" height="{bh0}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+26}" y="{by0+36}" font-family="{FONT_SANS}" font-size="21" font-weight="700" fill="{TEXT}">Caveat, v3.1 Stop-Guard &amp; LoopCD Recovery on GPQA Science</text>')

    bullets = [
        ("What broke in v3:", "Cut GPQA tokens -71% (18.7k → 5.5k), exiting derivations early."),
        ("v3.1 stop-guard:", "Penalizes emitting </think> earlier than stock Qwen3.8."),
        ("+ LoopCD (ω=0.15):", "Extrapolates (m₂ − m₁) before exit — cures 3-pass variance."),
        ("Verified result:", "GPQA Gate-50 jumps 62% → 80% (3p+CD) & 82% (4p); ties 24k full."),
    ]
    for idx, (head, desc) in enumerate(bullets):
        yy = by0 + 78 + idx * 50
        parts.append(f'<text x="{px+26}" y="{yy}" font-family="{FONT_SANS}" font-size="15" font-weight="700" fill="{C_T2}">{esc(head)}</text>')
        parts.append(f'<text x="{px+26}" y="{yy+21}" font-family="{FONT_SANS}" font-size="14" fill="{LIGHT}">{esc(desc)}</text>')

    # Bar chart on right half of bottom panel (GPQA Gate-50 n=50)
    hx0, hy0, hw, hh = 536, by0 + 68, 456, 166
    h_min, h_max = 50.0, 90.0

    def hy(v: float) -> float:
        return hy0 + hh - (v - h_min) / (h_max - h_min) * hh

    for v in [50, 60, 70, 80, 90]:
        yy = hy(v)
        parts.append(f'<line x1="{hx0}" y1="{yy:.1f}" x2="{hx0+hw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{hx0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="12.5" fill="{LABEL_SUB}">{v}%</text>')

    reg_bars = [
        ("v3 (2p)", "6.2k tok", 62.0, "31/50", C_STOCK_BAR, C_STOCK_TXT, False),
        ("v3.1 (3p)", "5.5k tok", 68.0, "34/50", "url(#t2Vert)", C_T2, False),
        ("3p + LoopCD ★", "5.5k tok", 80.0, "40/50", "url(#greenGrad)", C_GREEN, True),
    ]
    bw = 114
    gap = (hw - bw * 3) / 4
    for idx, (mname, msub, val, frac, fill, txtc, hi) in enumerate(reg_bars):
        bx = hx0 + gap + idx * (bw + gap)
        by = hy(val)
        bh = hy0 + hh - by
        stroke_attr = ' stroke="#A7F3D0" stroke-width="2"' if hi else ""
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="7" fill="{fill}"{stroke_attr}/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-9:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="15" font-weight="800" fill="{txtc}">{esc(frac)} ({val:.0f}%)</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{hy0+hh+22}" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{TEXT}">{esc(mname)}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{hy0+hh+41}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{LABEL_SUB}">{esc(msub)}</text>')

    svg = svg_shell(
        H,
        kicker="RUNTIME SCALING, V3.1 & LOOPCD RECOVERY",
        title="Dial Passes Up for Hard Code — Stabilize with LoopCD",
        subtitle="3 passes + LoopCD (ω=0.15) lifts coding & math while recovering +12 pts on GPQA Gate-50.",
        body="\n".join(parts),
        footer="v3.1 weights (ckpt_200.safetensors) & LoopCD plugin included in repo",
    )
    render_svg_to_png(svg, "03_depth_scaling_and_efficiency")


# ════════════════════════════════════════════════════════════════════════════
# CHART 4: LARGE-TYPE ARCHITECTURE & PLUGINS (1060 × 760)
# ════════════════════════════════════════════════════════════════════════════
def chart_04_architecture_card() -> None:
    H = 760
    parts = []

    dx, dy, dw, dh = 36, 148, 988, 214
    parts.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{dx+24}" y="{dy+30}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1.1" fill="{C_T2}">TOKEN PIPELINE (ALL 64 BASE QWEN3.8-27B LAYERS STAY FROZEN)</text>')

    boxes = [
        (56, dy+54, 166, 98, PANEL_ALT, BORDER, "1. ENTRY", "Layers 0–23", "Frozen 27B", LIGHT, TEXT),
        (250, dy+54, 174, 98, "#0B2438", C_T2, "2. ADAPTER", "240 MB (0.23%)", "Gated workspace", C_T2, TEXT),
        (452, dy+54, 206, 98, "#1E163B", C_T3, "3. LOOP × 2 or 3", "Layers 24–39", "16 middle layers", C_T3, TEXT),
        (686, dy+54, 152, 98, PANEL_ALT, BORDER, "4. EXIT", "Layers 40–63", "Frozen + LoRA", LIGHT, TEXT),
        (866, dy+54, 138, 98, "#06372C", C_GREEN, "5. DRAFTER", "BF16 MTP", "3.57 tok/step", C_GREEN, TEXT),
    ]
    for bx, by, bw, bh, fill, stroke, top, mid, bot, c_top, c_mid in boxes:
        parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="11" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by+28}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{c_top}">{esc(top)}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by+56}" text-anchor="middle" font-family="{FONT_SANS}" font-size="17" font-weight="800" fill="{c_mid}">{esc(mid)}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by+80}" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" fill="{LABEL_SUB}">{esc(bot)}</text>')

    for ax1, ax2 in [(222, 246), (424, 448), (658, 682), (838, 862)]:
        ay = dy + 103
        parts.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="{C_T2}" stroke-width="2.5" marker-end="url(#arrowCyan)"/>')

    loop_y = dy + 186
    parts.append(f'<path d="M 555,{dy+152} L 555,{loop_y} L 337,{loop_y} L 337,{dy+156}" fill="none" stroke="{C_T3}" stroke-width="2.5" stroke-dasharray="6,4" marker-end="url(#arrowViolet)"/>')
    parts.append(f'<rect x="366" y="{loop_y-12}" width="160" height="24" rx="12" fill="{PANEL}" stroke="{C_T3}" stroke-width="1.2"/>')
    parts.append(f'<text x="446" y="{loop_y+4}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_T3}">Repeat pass 2 .. T</text>')

    tx, ty, tw, th = 36, 380, 988, 316
    parts.append(f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    col_metric = 60
    col_qwen = 270
    col_loop = 508
    col_ink = 804

    parts.append(f'<rect x="{col_loop-14}" y="{ty+10}" width="282" height="{th-20}" rx="10" fill="#0B2236" stroke="#0EA5E9" stroke-opacity="0.5" stroke-width="1.2"/>')

    hy = ty + 38
    parts.append(f'<text x="{col_metric}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_T2}">SPEC / SUITE</text>')
    parts.append(f'<text x="{col_qwen}" y="{hy}" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{TEXT}">Stock Qwen3.8</text>')
    parts.append(f'<text x="{col_loop}" y="{hy}" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{C_T2}">Looped Qwen3.8 ★</text>')
    parts.append(f'<text x="{col_ink}" y="{hy}" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{C_INK}">Inkling-2-Mini</text>')
    parts.append(f'<line x1="{tx+18}" y1="{hy+14}" x2="{tx+tw-18}" y2="{hy+14}" stroke="{BORDER}" stroke-width="1.2"/>')

    spec_rows = [
        ("Architecture", "27B · 1 pass", "Frozen 27B + 240 MB loop", "Baseline 3-pass MoE"),
        ("LiveCodeBench v6", "72.6% (31.6k)", "78.9% 80k · 85.0% v3.1 64k", "82.3% (23.2k)"),
        ("AIME 24 / 25", "93.3% / 90.0%", "96.7% / 90.0% (3p+CD, -49% tok)", "96.7% AIME 25"),
        ("MBPP+ Direct", "77.5% (108 tok)", "79.6% (93 tok · +2.1)", "77.8% (395 tok)"),
        ("Serving", "Built-in", "mlx-serve & vLLM (+LoopCD)", "Built-in"),
    ]

    for idx, (m, qv, lv, iv) in enumerate(spec_rows):
        ry = hy + 45 + idx * 48
        if idx > 0:
            parts.append(f'<line x1="{tx+18}" y1="{ry-26}" x2="{tx+tw-18}" y2="{ry-26}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{col_metric}" y="{ry}" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">{esc(m)}</text>')
        parts.append(f'<text x="{col_qwen}" y="{ry}" font-family="{FONT_MONO}" font-size="14" fill="{LIGHT}">{esc(qv)}</text>')
        lv_col = C_GREEN if idx in (1, 2, 3) else C_T2
        parts.append(f'<text x="{col_loop}" y="{ry}" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{lv_col}">{esc(lv)}</text>')
        parts.append(f'<text x="{col_ink}" y="{ry}" font-family="{FONT_MONO}" font-size="14" fill="{C_INK}">{esc(iv)}</text>')

    svg = svg_shell(
        H,
        kicker="ARCHITECTURE & ZERO-FORK PLUGINS",
        title="Loop Middle Layers 24–39, Keep the 27B Model Frozen",
        subtitle="Standalone plugins for mlx-serve (Apple Silicon) and vLLM (CUDA).",
        body="\n".join(parts),
        footer="Works on 4-bit, 8-bit, FP8, or BF16 Qwen3.8-27B weights",
    )
    render_svg_to_png(svg, "04_architecture_and_training_card")


# ════════════════════════════════════════════════════════════════════════════
# CHART 5: LOOPCD-HIDDEN PAIRED LIFT + TOKEN COMPRESSION (1060 × 920)
# ════════════════════════════════════════════════════════════════════════════
def chart_05_loopcd_blog() -> None:
    H = 920
    parts = []

    ly = 156
    legend = [
        (36, C_STOCK_BAR, TEXT, "Stock Qwen3.8-27B"),
        (264, "url(#t3Grad)", TEXT, "Looped (LoopCD off)"),
        (506, "url(#greenGrad)", C_GREEN, "Looped + LoopCD-Hidden (0 extra FLOPs)"),
    ]
    for lx, fill, tc, label in legend:
        stroke = ' stroke="#94A3B8" stroke-width="1"' if fill == C_STOCK_BAR else ""
        parts.append(f'<rect x="{lx}" y="{ly-12}" width="17" height="15" rx="4" fill="{fill}"{stroke}/>')
        parts.append(f'<text x="{lx+24}" y="{ly+1}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{tc}">{esc(label)}</text>')

    px, py, pw, ph = 36, 178, 988, 634
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    col_bench = 58
    bar_x = 294
    bar_w = 304
    col_tok = 684
    col_cd = 856

    hy = py + 34
    parts.append(f'<text x="{col_bench}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_T2}">SUITE (24K PAIRED)</text>')
    parts.append(f'<text x="{bar_x}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_T2}">ACCURACY: STOCK → LOOPED → +LOOPCD</text>')
    parts.append(f'<text x="{col_tok}" y="{hy}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_GREEN}">AVG TOKENS</text>')
    parts.append(f'<text x="{col_cd + 70}" y="{hy}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{TEXT}">LOOPCD LIFT</text>')
    parts.append(f'<line x1="{px+18}" y1="{hy+14}" x2="{px+pw-18}" y2="{hy+14}" stroke="{BORDER}" stroke-width="1.2"/>')

    vmin, vmax = 50.0, 100.0

    def w_for(val: float) -> float:
        return max(14.0, (val - vmin) / (vmax - vmin) * bar_w)

    for tick in [60, 70, 80, 90, 100]:
        gx = bar_x + w_for(tick)
        parts.append(f'<line x1="{gx:.1f}" y1="{hy+16}" x2="{gx:.1f}" y2="{py+ph-28}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py+ph-9}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{LABEL_SUB}">{tick}%</text>')

    rows = [
        ("LiveCodeBench v6", "v3.1 · 40 probs · 3p", 55.0, 67.5, 77.5, "27.4k → 8.9k", "-67% tokens", "+10.0 pts", "+22.5 vs Stock"),
        ("GPQA Gate-50", "v3.1 · 50 probs · 3p", 86.0, 68.0, 80.0, "17.3k → 5.5k", "-68% tokens", "+12.0 pts", "7 wins / 1 loss"),
        ("AIME 2025", "v3.1 · 30 probs · 3p", 73.3, 86.7, 90.0, "19.0k → 10.0k", "-48% tokens", "+3.3 pts", "Ties 80k Stock"),
        ("AIME 2024", "v3.1 · 30 probs · 2p", 83.3, 83.3, 93.3, "18.7k → 9.0k", "-52% tokens", "+10.0 pts", "3 wins / 0 loss"),
        ("HumanEvalFix", "v3 · 164 probs · 3p", 98.2, 95.1, 97.0, "2,286 → 223", "-90% tokens", "+1.9 pts", "159/164 pass"),
        ("MMLU-Pro", "v3 · 150 probs · 3p", 86.0, 88.7, 89.3, "4,580 → 1,432", "-69% tokens", "+0.6 pt", "+3.3 vs Stock"),
    ]

    for idx, (name, sub, s_acc, l_acc, cd_acc, tok_ch, tok_pct, cd_lift, cd_sub) in enumerate(rows):
        ry = hy + 42 + idx * 88
        if idx > 0:
            parts.append(f'<line x1="{px+18}" y1="{ry-16}" x2="{px+pw-18}" y2="{ry-16}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{col_bench}" y="{ry+14}" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{col_bench}" y="{ry+36}" font-family="{FONT_SANS}" font-size="13.5" fill="{LABEL_SUB}">{esc(sub)}</text>')

        ws = w_for(s_acc)
        wl = w_for(l_acc)
        wc = w_for(cd_acc)

        parts.append(f'<rect x="{bar_x}" y="{ry-6}" width="{ws:.1f}" height="13" rx="3.5" fill="{C_STOCK_BAR}"/>')
        parts.append(f'<text x="{bar_x + ws + 7:.1f}" y="{ry+5}" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="{C_STOCK_TXT}">{s_acc:.1f}%</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry+11}" width="{wl:.1f}" height="13" rx="3.5" fill="url(#t3Grad)"/>')
        parts.append(f'<text x="{bar_x + wl + 7:.1f}" y="{ry+22}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_T3}">{l_acc:.1f}%</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry+28}" width="{wc:.1f}" height="15" rx="4" fill="url(#greenGrad)"/>')
        parts.append(f'<text x="{bar_x + wc + 7:.1f}" y="{ry+40}" font-family="{FONT_MONO}" font-size="13.5" font-weight="800" fill="{C_GREEN}">{cd_acc:.1f}% ★</text>')

        parts.append(f'<text x="{col_tok}" y="{ry+14}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{LIGHT}">{esc(tok_ch)}</text>')
        parts.append(f'<text x="{col_tok}" y="{ry+35}" font-family="{FONT_MONO}" font-size="13" font-weight="700" fill="{C_GREEN}">{esc(tok_pct)}</text>')

        parts.append(f'<rect x="{col_cd}" y="{ry-2}" width="142" height="44" rx="9" fill="#063E31" stroke="{C_GREEN}" stroke-opacity="0.75" stroke-width="1.3"/>')
        parts.append(f'<text x="{col_cd + 71}" y="{ry+18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14.5" font-weight="800" fill="{C_GREEN}">{esc(cd_lift)}</text>')
        parts.append(f'<text x="{col_cd + 71}" y="{ry+35}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="600" fill="#CBD5E1">{esc(cd_sub)}</text>')

    parts.append(f'<rect x="36" y="824" width="988" height="38" rx="8" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="54" y="848" font-family="{FONT_SANS}" font-size="14" fill="{LIGHT}">Pooled across all 314 v3.1 3-pass problems: <tspan font-weight="700" fill="{C_GREEN}">85.7% → 88.9% (+3.2 pts, 15 wins / 5 losses)</tspan> · Thanks <tspan fill="{C_T2}">@beamivalice</tspan> (sushi / mlx-serve#1348)</text>')

    svg = svg_shell(
        H,
        kicker="UPDATE · LOOPCD-HIDDEN CONTRASTIVE DECODING (ARXIV:2610.02185)",
        title="How Much LoopCD Lifts Accuracy for Free (0 Extra FLOPs)",
        subtitle="Extrapolating the hidden-state step between the last two passes boosts accuracy with zero extra KV cache.",
        body="\n".join(parts),
        footer="Exact paired seeds (seed = 42 + i) on vLLM BF16 · 3 passes + LoopCD (ω=0.15) is now the default",
    )
    render_svg_to_png(svg, "05_loopcd_lift_and_tokens")


def main() -> None:
    chart_01_hero_benchmarks()
    chart_02_speed_latency()
    chart_03_depth_efficiency()
    chart_04_architecture_card()
    chart_05_loopcd_blog()
    print("All 5 large-type 1060px release charts regenerated cleanly.")


if __name__ == "__main__":
    main()
