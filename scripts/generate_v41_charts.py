#!/usr/bin/env python3
"""Generate 2x Retina blog & repo charts (1060px canvas, SVG + PNG) for the
Looped Qwen3.8-27B v4 / v4.1 Wide-Open-Channel & d=1 LoRA Ablation update.
"""
from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/charts"
OUT.mkdir(parents=True, exist_ok=True)

W = 1060
PANEL = "#111A2E"
PANEL_ALT = "#16223B"
BORDER = "#28395E"
GRID = "#1E2D4D"

TEXT = "#F8FAFC"
LIGHT = "#E2E8F0"
SUB = "#94A3B8"

C_STOCK = "#475569"
C_D1 = "#F59E0B"
C_CYAN = "#38BDF8"
C_VIOLET = "#A78BFA"
C_GREEN = "#34D399"
C_CORAL = "#FB7185"

FONT_SANS = "SF Pro Display, Inter, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, JetBrains Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def svg_shell(h: int, kicker: str, title: str, subtitle: str, body: str, footer: str, badge: str = "POST-UPDATE DATA · DEC 4 v4.1") -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1D"/>
      <stop offset="55%" stop-color="#0E172B"/>
      <stop offset="100%" stop-color="#091020"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="20%" cy="0%" r="60%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#FBBF24"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{h}" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{h}" fill="url(#topGlow)"/>
  <rect x="36" y="30" width="11" height="11" rx="3" fill="{C_CYAN}"/>
  <text x="56" y="40" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.4" fill="{C_CYAN}">{esc(kicker)}</text>
  <rect x="694" y="21" width="330" height="26" rx="13" fill="#064E3B" stroke="{C_GREEN}" stroke-width="1.2"/>
  <text x="859" y="38" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.6" fill="{C_GREEN}">{esc(badge)}</text>
  <text x="36" y="76" font-family="{FONT_SANS}" font-size="26.5" font-weight="800" fill="{TEXT}" letter-spacing="-0.4">{esc(title)}</text>
  <text x="36" y="104" font-family="{FONT_SANS}" font-size="15.2" fill="{LIGHT}">{esc(subtitle)}</text>
  <line x1="36" y1="122" x2="1024" y2="122" stroke="{BORDER}" stroke-width="1"/>
  {body}
  <text x="36" y="{h - 20}" font-family="{FONT_MONO}" font-size="11.5" fill="{SUB}">{esc(footer)}</text>
</svg>
"""


def build_chart_08_ablation() -> str:
    # Panel A (top): Gate Opening & Strict Progressive NLL Ordering (y=140..440)
    # Panel B (bottom): 1-Pass Same-LoRA (d=1) vs Looped (T=2/T=3 + LoopCD) Paired Bars (y=462..875)
    parts = []
    parts.append(f'<rect x="36" y="140" width="988" height="296" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="58" y="172" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_CYAN}">1. RECURRENT GATE FORENSICS &amp; HELD-OUT VALIDATION NLL (22,386 TOKENS, 0.00% CONTAMINATION)</text>')
    parts.append(f'<line x1="58" y1="186" x2="1002" y2="186" stroke="{BORDER}" stroke-width="1"/>')

    # Left sub-card: Gate Magnitude |tanh(g_state)| (L39 -> L24)
    parts.append(f'<rect x="58" y="202" width="435" height="214" rx="10" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="76" y="228" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">Inter-Pass State Gate |tanh(g_state)|</text>')
    parts.append(f'<text x="76" y="248" font-family="{FONT_SANS}" font-size="12.5" fill="{SUB}">RMS-matched entry + 150 frozen-LoRA steps widens carry 6.2x</text>')

    gate_rows = [
        ("v3.1 (Pre-Update)", 1.54, 4.1, C_STOCK, "1.54% (4.1% max)"),
        ("v4 Ph-A (Post-Upd)", 9.12, 34.6, "url(#cyanGrad)", "9.12% (34.6% max)"),
        ("v4.1 Final (Post-Upd)", 9.47, 37.1, "url(#greenGrad)", "9.47% (37.1% max)"),
    ]
    for idx, (lbl, mean_v, _max_v, col, tag) in enumerate(gate_rows):
        y = 272 + idx * 46
        parts.append(f'<text x="76" y="{y + 13}" font-family="{FONT_MONO}" font-size="11.8" fill="{LIGHT}">{esc(lbl)}</text>')
        bw = max(8.0, mean_v * 11.0)
        parts.append(f'<rect x="234" y="{y}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{242 + bw:.1f}" y="{y + 14}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700" fill="{TEXT}">{esc(tag)}</text>')

    # Right sub-card: v4.1 Step-900 Strict Progressive NLL Ordering
    parts.append(f'<rect x="512" y="202" width="490" height="214" rx="10" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="530" y="228" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">v4.1 Held-Out NLL Ordering (Lower = Better)</text>')
    parts.append(f'<text x="530" y="248" font-family="{FONT_SANS}" font-size="12.5" fill="{SUB}">Every extra pass lowers NLL below its own 1-Pass Same-LoRA (d=1)</text>')

    nll_rows = [
        ("Stock Qwen3.8 (T=1, 64L)", 0.22769, C_STOCK, "0.22769 nats"),
        ("v4.1 @ d=1 (Same-LoRA, 64L)", 0.18490, "url(#amberGrad)", "0.18490 (-18.8%)"),
        ("v4.1 @ T=2 (Looped, 80L)", 0.17432, "url(#cyanGrad)", "0.17432 (-23.4%)"),
        ("v4.1 @ T=3 (Looped, 96L)", 0.17350, "url(#greenGrad)", "0.17350 (-23.8%)"),
    ]
    for idx, (lbl, val, col, tag) in enumerate(nll_rows):
        y = 266 + idx * 36
        parts.append(f'<text x="530" y="{y + 13}" font-family="{FONT_MONO}" font-size="11.8" fill="{LIGHT}">{esc(lbl)}</text>')
        bw = (val - 0.14) * 1450.0
        parts.append(f'<rect x="738" y="{y}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{745 + bw:.1f}" y="{y + 13}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700" fill="{TEXT}">{esc(tag)}</text>')

    # Panel B: Paired Generative Ablations (d=1 Same-LoRA vs Looped)
    parts.append(f'<rect x="36" y="454" width="988" height="418" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="58" y="486" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="0.9" fill="{C_GREEN}">2. PAIRED ABLATION: SAME CHECKPOINT AT d=1 VS. LOOPED (28K CAP)</text>')
    # Legend
    parts.append(f'<rect x="634" y="473" width="15" height="13" rx="3" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="655" y="484" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{LIGHT}">d=1 (1-Pass Same-LoRA)</text>')
    parts.append(f'<rect x="832" y="473" width="15" height="13" rx="3" fill="url(#greenGrad)"/>')
    parts.append(f'<text x="853" y="484" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{C_GREEN}">Looped (T=2 / T=3 + CD)</text>')
    parts.append(f'<line x1="58" y1="500" x2="1002" y2="500" stroke="{BORDER}" stroke-width="1"/>')

    # Scale: 50% -> x=305, 100% -> x=705 (8.0 px per 1%)
    for pct in (60, 70, 80, 90, 100):
        gx = int(305 + (pct - 50) * 8.0)
        parts.append(f'<line x1="{gx}" y1="508" x2="{gx}" y2="836" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx}" y="855" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{SUB}">{pct}%</text>')

    ab_rows = [
        ("v4 LiveCodeBench v6", "Same v4 weights · 60 probs", 56.67, 66.67, "+10.0 pts (+8/-2)"),
        ("v4 AIME 2025", "Same v4 weights · 30 probs", 66.67, 76.67, "+10.0 pts (+5/-2)"),
        ("v4 7-Suite Macro Avg", "648 probs (vs 83.2% Matched T=1)", 81.84, 85.32, "+3.48 pts over d=1"),
        ("v3.1 LiveCodeBench v6", "Same v3.1 weights · 60 probs", 68.33, 80.00, "+11.7 pts (+8/-1)"),
        ("v3.1 AIME 2025", "Same v3.1 weights · 30 probs", 73.33, 86.67, "+13.3 pts (+4/-0)"),
        ("v3.1 7-Suite Macro Avg", "648 probs · p=0.0066 on <think>", 85.41, 88.98, "+3.57 pts over d=1"),
        ("v4.1 HumanEvalFix", "Same v4.1 weights · 164 probs", 95.73, 98.17, "+2.44 pts (+4/-0, -34% tok)"),
    ]

    for idx, (title, sub, d1_v, lp_v, delta_txt) in enumerate(ab_rows):
        y = 516 + idx * 46
        parts.append(f'<text x="58" y="{y + 15}" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{TEXT}">{esc(title)}</text>')
        parts.append(f'<text x="58" y="{y + 32}" font-family="{FONT_SANS}" font-size="12" fill="{SUB}">{esc(sub)}</text>')
        w_d1 = max(6.0, (d1_v - 50.0) * 8.0)
        w_lp = max(6.0, (lp_v - 50.0) * 8.0)
        parts.append(f'<rect x="305" y="{y + 2}" width="{w_d1:.1f}" height="14" rx="3" fill="url(#amberGrad)"/>')
        parts.append(f'<text x="{312 + w_d1:.1f}" y="{y + 13}" font-family="{FONT_MONO}" font-size="11.5" fill="{LIGHT}">{d1_v:.2f}%</text>')
        parts.append(f'<rect x="305" y="{y + 19}" width="{w_lp:.1f}" height="15" rx="3" fill="url(#greenGrad)"/>')
        parts.append(f'<text x="{312 + w_lp:.1f}" y="{y + 31}" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_GREEN}">{lp_v:.2f}%</text>')
        parts.append(f'<text x="1002" y="{y + 23}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_CYAN}">{esc(delta_txt)}</text>')

    return svg_shell(
        912,
        "ANSWERING THE d=1 SINGLE-PASS LORA CRITIQUE",
        "Recurrent Depth Is Not a Disguised T=1 LoRA",
        "Holding learned LoRA weights 100% fixed, enabling the recurrent loop adds +2.4 to +13.3 pts & cuts tokens up to 34%.",
        "\n  ".join(parts),
        "Source: Paired vLLM 0.34.0 BF16 evaluations (seed = 42 + i, enable_prefix_caching=False, 67,225-8-gram 0.00% contamination audit).",
    )


def build_chart_09_v41_scorecard() -> str:
    parts = []
    # Legend row
    parts.append(f'<rect x="36" y="138" width="15" height="14" rx="3" fill="{C_STOCK}"/>')
    parts.append(f'<text x="56" y="150" font-family="{FONT_SANS}" font-size="13.2" font-weight="600" fill="{LIGHT}">Stock 27B (64L)</text>')
    parts.append(f'<rect x="202" y="138" width="15" height="14" rx="3" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="222" y="150" font-family="{FONT_SANS}" font-size="13.2" font-weight="600" fill="{LIGHT}">Post-Upd Matched T=1 (64L)</text>')
    parts.append(f'<rect x="448" y="138" width="15" height="14" rx="3" fill="url(#violetGrad)"/>')
    parts.append(f'<text x="468" y="150" font-family="{FONT_SANS}" font-size="13.2" font-weight="600" fill="{C_VIOLET}">Pre-Upd v3.1 T=3+CD (96L)</text>')
    parts.append(f'<rect x="698" y="138" width="15" height="14" rx="3" fill="url(#greenGrad)"/>')
    parts.append(f'<text x="718" y="150" font-family="{FONT_SANS}" font-size="13.2" font-weight="700" fill="{C_GREEN}">Post-Upd v4.1 Open-Ch T=3+CD</text>')

    parts.append(f'<rect x="36" y="168" width="988" height="668" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="58" y="200" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_CYAN}">BENCHMARK SUITE (28K CAP)</text>')
    parts.append(f'<text x="295" y="200" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{C_CYAN}">ACCURACY (55% - 100%)</text>')
    parts.append(f'<text x="760" y="200" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="0.8" fill="{C_GREEN}">v4.1 TOKENS &amp; LIFT VS STOCK</text>')
    parts.append(f'<line x1="54" y1="214" x2="1006" y2="214" stroke="{BORDER}" stroke-width="1.2"/>')

    # Scale: 55% -> x=295, 100% -> x=677.5 (8.5 px per 1%)
    for pct in (60, 70, 80, 90, 100):
        gx = 295 + (pct - 55) * 8.5
        parts.append(f'<line x1="{gx:.1f}" y1="220" x2="{gx:.1f}" y2="795" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="816" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{SUB}">{pct}%</text>')

    suites = [
        ("AIME 2025 Official", "Olympiad Math · 30 probs", 70.00, 76.67, 86.67, 90.00, "14.6k -> 11.7k (-20%)", "+20.0 pts (+3.3 vs v3.1)"),
        ("AIME 2024 Official", "Olympiad Math · 30 probs", 76.67, 76.67, 83.33, 86.67, "13.4k -> 10.6k (-21%)", "+10.0 pts (+3.3 vs v3.1)"),
        ("LiveCodeBench v6", "Comp. Coding · 60 probs", 60.00, 60.00, 80.00, 71.67, "15.6k -> 13.1k (-16%)", "+11.7 pts (95.6% fin.)"),
        ("HumanEvalFix", "Bug Repair · 164 probs", 98.17, 96.34, 97.56, 98.17, "1,955 -> 1,208 (-38%)", "Ties ceiling (+0.6 vs v3.1)"),
        ("Agentic State Planner", "Multi-Step Sim · 80 probs", 100.00, 100.00, 100.00, 100.00, "2,920 -> 2,557 (-12%)", "100.0% ceiling"),
        ("BFCL v3 Tool Calling", "AST Function Call · 120 probs", 93.33, 91.67, 94.17, 92.50, "251 -> 260 tok", "92.5% (+0.8 vs Matched T=1)"),
        ("4-Reasoning-Suite Avg", "LCBv6 + AIME24/25 + HEFix", 76.21, 77.42, 86.89, 86.63, "+18 wins / -2 losses", "+10.42 pts (p = 0.0004)"),
        ("7-Suite Macro Avg", "All 648 Paired Problems", 82.75, 83.21, 88.98, 88.06, "88.50% w/ Direct w=0", "+5.31 pts vs Stock"),
    ]

    for idx, (name, sub, st_v, mt_v, v31_v, v41_v, tok_s, lift_s) in enumerate(suites):
        y = 226 + idx * 71
        if idx >= 6:
            parts.append(f'<rect x="48" y="{y - 4}" width="964" height="66" rx="8" fill="{PANEL_ALT}" opacity="0.65"/>')
        parts.append(f'<text x="58" y="{y + 20}" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="58" y="{y + 40}" font-family="{FONT_SANS}" font-size="12.5" fill="{SUB}">{esc(sub)}</text>')

        bars = [
            (st_v, C_STOCK, LIGHT, False),
            (mt_v, "url(#amberGrad)", LIGHT, False),
            (v31_v, "url(#violetGrad)", C_VIOLET, False),
            (v41_v, "url(#greenGrad)", C_GREEN, True),
        ]
        for b_i, (val, fill, tcol, bold) in enumerate(bars):
            by = y + 3 + b_i * 14
            bw = max(5.0, (val - 55.0) * 8.5)
            parts.append(f'<rect x="295" y="{by}" width="{bw:.1f}" height="11.5" rx="3" fill="{fill}"/>')
            fw = "700" if bold else "500"
            parts.append(f'<text x="{301 + bw:.1f}" y="{by + 10}" font-family="{FONT_MONO}" font-size="11" font-weight="{fw}" fill="{tcol}">{val:.2f}%</text>')

        parts.append(f'<text x="760" y="{y + 22}" font-family="{FONT_MONO}" font-size="12" fill="{LIGHT}">{esc(tok_s)}</text>')
        parts.append(f'<text x="760" y="{y + 42}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_GREEN}">{esc(lift_s)}</text>')

    return svg_shell(
        884,
        "ZERO-CONTAMINATED WIDE-OPEN-CHANNEL EVALUATION (648 PROBLEMS)",
        "v4.1 Open-Channel & v3.1 vs. Stock Qwen3.8-27B & Standalone T=1 LoRA",
        "Strict 0.00% eval overlap · 9.47% inter-pass gate (6.2x v3.1) · +10.4 pts across reasoning suites in 16%-38% fewer tokens.",
        "\n  ".join(parts),
        "Evaluated on vLLM 0.34.0 BF16 (max_tokens = 28,672 on <think>, deterministic seed = 42 + i). Both v3.1 and v4.1 ship on Hugging Face.",
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-dir", action="append", default=[], help="Optional extra output directories for PNGs")
    args = ap.parse_args()

    targets = [
        ("08_v41_open_channel_ablation", build_chart_08_ablation()),
        ("09_v41_28k_paired_scorecard", build_chart_09_v41_scorecard()),
    ]
    for stem, svg_txt in targets:
        svg_p = OUT / f"{stem}.svg"
        png_p = OUT / f"{stem}.png"
        svg_p.write_text(svg_txt)
        subprocess.run(["rsvg-convert", "-z", "2.0", str(svg_p), "-o", str(png_p)], check=True)
        print(f"Rendered {png_p} ({png_p.stat().st_size // 1024} KB)")
        for raw_d in args.extra_dir:
            ed = Path(raw_d)
            if ed.is_dir():
                shutil.copy2(png_p, ed / png_p.name)


if __name__ == "__main__":
    main()
