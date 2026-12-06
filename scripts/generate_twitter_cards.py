"""Generate 16:9 X/Twitter-native high-impact social cards (1200x675 @ 2x = 2400x1350)
for the Looped Qwen3.8-27B v3 launch thread.

Framing:
  "Can we bring the architectural benefits of Inkling-2-Mini (recurrent latent passes + MTP)
   to frozen Qwen3.8-27B with a 0.23% adapter? Look how much improvement it got —
   with HuggingFace download + mlx-serve & vLLM PRs."

100% PUBLIC THIRD-PARTY BENCHMARKS ONLY (official 80k EvalScope + EvalPlus).

Outputs into `assets/charts/twitter/`:
  1. x_01_hook_hero.png          — Tweet 1: Architectural thesis + 3 headline gains + HF/PRs bar
  2. x_02_accuracy_battle.png    — Tweet 2: 3-panel official benchmark gains + Inkling reference
  3. x_03_faster_not_slower.png  — Tweet 3: 53%–69% fewer tokens + 99% MTP speed parity
  4. x_04_t3_math_scaling.png    — Tweet 4: LiveCodeBench T=3 scaling, v3.1 fix & HF/mlx-serve/vLLM PRs
"""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/charts/twitter"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1200, 675

BG = "#080D1A"
PANEL = "#11192E"
PANEL_ALT = "#16213B"
BORDER = "#253459"
GRID = "#1E2B4A"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
SUBTLE = "#64748B"

C_BASE = "#94A3B8"
C_BASE_FILL = "#475569"
C_T2 = "#38BDF8"
C_T3 = "#A78BFA"
C_INK = "#F59E0B"
C_GREEN = "#34D399"
C_TEAL = "#2DD4BF"

FONT_SANS = "SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render(svg_text: str, stem: str, zoom: float = 2.0) -> Path:
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    svg_path.write_text(svg_text)
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)], check=True)
    print(f"rendered {png_path} ({png_path.stat().st_size // 1024} KB)")
    return png_path


def x_shell(kicker: str, title: str, body: str, footer_left: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070B17"/>
      <stop offset="55%" stop-color="#0E172E"/>
      <stop offset="100%" stop-color="#080D1B"/>
    </linearGradient>
    <radialGradient id="glowCyan" cx="15%" cy="0%" r="60%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowViolet" cx="92%" cy="12%" r="55%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cyanBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="violetBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="amberBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <linearGradient id="greenBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#glowCyan)"/>
  <rect width="{W}" height="{H}" fill="url(#glowViolet)"/>

  <rect x="44" y="34" width="11" height="11" rx="3" fill="{C_T2}"/>
  <text x="66" y="44" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" letter-spacing="1.6" fill="{C_T2}">{esc(kicker)}</text>
  <text x="44" y="94" font-family="{FONT_SANS}" font-size="36" font-weight="800" fill="{TEXT}" letter-spacing="-0.6">{esc(title)}</text>

  {body}

  <line x1="44" y1="{H - 52}" x2="{W - 44}" y2="{H - 52}" stroke="{BORDER}" stroke-width="1"/>
  <text x="44" y="{H - 24}" font-family="{FONT_MONO}" font-size="13" fill="{MUTED}">{esc(footer_left)}</text>
  <text x="{W - 44}" y="{H - 24}" text-anchor="end" font-family="{FONT_MONO}" font-size="13" font-weight="600" fill="{C_T2}">github.com/jasontitus/loopedqwen</text>
</svg>
"""


# ════════════════════════════════════════════════════════════════════════════
# X CARD 1: ARCHITECTURAL THESIS + 3 HEADLINE GAINS + HF / PRs BAR
# ════════════════════════════════════════════════════════════════════════════
def card_01_hook() -> None:
    parts = []
    parts.append(f'<text x="44" y="130" font-family="{FONT_SANS}" font-size="19.5" font-weight="400" fill="{MUTED}">Retrofitting Inkling-2-Mini’s recurrent latent passes + native MTP onto frozen Qwen3.8-27B (+0.23% params).</text>')

    cards = [
        (
            44, C_T3, "#1A1336",
            "COMPETITIVE CODING",
            "+6.3 pp",
            "LiveCodeBench v6",
            "72.6% Base → 78.9% (T=3)",
            "Closes 65% of gap to Inkling 82.3%",
        ),
        (
            422, C_T2, "#0B2036",
            "OLYMPIAD MATH (80K)",
            "96.7%",
            "AIME 2024 Official",
            "93.3% Base → 96.7% (T=2)",
            "-53% tokens · 0 cap timeouts",
        ),
        (
            800, C_GREEN, "#062B25",
            "TOKEN & SPEED GAIN",
            "-58%",
            "Fewer Surface Tokens",
            "36.7 vs 37.1 tok/s via BF16 MTP",
            "3.7× faster 10-suite eval",
        ),
    ]

    for cx, accent, bg_tint, tag, big, metric, line1, line2 in cards:
        cw, ch, cy = 356, 354, 162
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="18" fill="{bg_tint}" stroke="{accent}" stroke-opacity="0.55" stroke-width="1.8"/>')
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="6" rx="3" fill="{accent}"/>')
        parts.append(f'<text x="{cx+26}" y="{cy+44}" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.3" fill="{accent}">{esc(tag)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+138}" font-family="{FONT_SANS}" font-size="60" font-weight="800" letter-spacing="-1.6" fill="{TEXT}">{esc(big)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+190}" font-family="{FONT_SANS}" font-size="23" font-weight="700" fill="{accent}">{esc(metric)}</text>')
        parts.append(f'<line x1="{cx+26}" y1="{cy+218}" x2="{cx+cw-26}" y2="{cy+218}" stroke="{BORDER}" stroke-width="1"/>')
        parts.append(f'<text x="{cx+26}" y="{cy+258}" font-family="{FONT_SANS}" font-size="16.5" font-weight="600" fill="{TEXT}">{esc(line1)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+288}" font-family="{FONT_SANS}" font-size="15.5" font-weight="400" fill="{MUTED}">{esc(line2)}</text>')

    parts.append(f'<rect x="44" y="540" width="1112" height="58" rx="12" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    pills = [
        (68, C_T2, "HF: ~1 GB overlay"),
        (322, C_GREEN, "mlx-serve plugin (Apple Silicon)"),
        (676, C_T3, "vLLM plugin (CUDA / H200)"),
        (966, C_INK, "Runtime T=1 / 2 / 3"),
    ]
    for px, pcol, label in pills:
        parts.append(f'<circle cx="{px}" cy="569" r="5" fill="{pcol}"/>')
        parts.append(f'<text x="{px+14}" y="574" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{TEXT}">{esc(label)}</text>')

    svg = x_shell(
        kicker="BRINGING INKLING-2-MINI ARCHITECTURE TO QWEN3.8-27B",
        title="Latent Recurrent Depth on Frozen 27B",
        body="\n".join(parts),
        footer_left="Official 80k EvalScope benchmarks · 62.8M gated workspace adapter (0.23% of 27B)",
    )
    render(svg, "x_01_hook_hero")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 2: 3-PANEL OFFICIAL BENCHMARK GAINS + INKLING REFERENCE
# ════════════════════════════════════════════════════════════════════════════
def card_02_accuracy() -> None:
    parts = []

    ly = 132
    items = [
        (44, C_BASE_FILL, C_BASE, "Qwen3.8-27B Base"),
        (274, C_T2, C_T2, "Looped Qwen3.8 v3 (T=2)"),
        (562, C_T3, C_T3, "Looped v3 (T=3)"),
        (792, C_INK, C_INK, "Inkling-2-Mini (3p MoE ref)"),
    ]
    for lx, fill, stroke, txt in items:
        parts.append(f'<rect x="{lx}" y="{ly-12}" width="16" height="16" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx+24}" y="{ly+1}" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{TEXT}">{esc(txt)}</text>')

    panels = [
        (
            44, "LiveCodeBench v6", "80k · 31.6k → 15.1k vs 23.2k Ink",
            "+6.3 pp · 35% fewer tok than Inkling",
            68.0, 86.0,
            [
                ("Base (31.6k)", 72.6, C_BASE_FILL, C_BASE, False),
                ("T=3 ★ (15.1k)", 78.9, "url(#violetBar)", C_T3, True),
                ("Ink (23.2k)", 82.3, "url(#amberBar)", C_INK, False),
            ],
        ),
        (
            422, "AIME Olympiad Math", "80k · 20.2k → 9.5k vs 17.2k Ink",
            "96.7% AIME24 · 90.0% AIME25 @ 24k (+CD)",
            88.0, 99.0,
            [
                ("Base (20.2k)", 93.3, C_BASE_FILL, C_BASE, False),
                ("T=2 ★ (9.5k)", 96.7, "url(#cyanBar)", C_T2, True),
                ("Ink (17.2k)", 96.7, "url(#amberBar)", C_INK, False),
            ],
        ),
        (
            800, "MBPP+ Direct", "EvalPlus · 108 → 93 vs 395 Ink",
            "+2.1 pp vs Base · 4.2× shorter than Ink",
            74.0, 82.0,
            [
                ("Base (108t)", 77.5, C_BASE_FILL, C_BASE, False),
                ("Ink (395t)", 77.8, "url(#amberBar)", C_INK, False),
                ("T=2 ★ (93t)", 79.6, "url(#cyanBar)", C_T2, True),
            ],
        ),
    ]

    for px, btitle, bsub, delta, vmin, vmax, bars in panels:
        pw, ph, py = 356, 444, 158
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
        parts.append(f'<text x="{px+24}" y="{py+38}" font-family="{FONT_SANS}" font-size="22" font-weight="700" fill="{TEXT}">{esc(btitle)}</text>')
        parts.append(f'<text x="{px+24}" y="{py+62}" font-family="{FONT_MONO}" font-size="13" fill="{MUTED}">{esc(bsub)}</text>')

        parts.append(f'<rect x="{px+20}" y="{py+78}" width="{pw-40}" height="32" rx="8" fill="#072B24" stroke="{C_GREEN}" stroke-opacity="0.5" stroke-width="1"/>')
        parts.append(f'<text x="{px+pw/2:.1f}" y="{py+99}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_GREEN}">{esc(delta)}</text>')

        gx0, gy0, gw, gh = px + 28, py + 144, pw - 56, 232
        parts.append(f'<line x1="{gx0}" y1="{gy0+gh}" x2="{gx0+gw}" y2="{gy0+gh}" stroke="{BORDER}" stroke-width="1.5"/>')

        bw = 74
        gap = (gw - 3 * bw) / 4
        for idx, (mlbl, val, fill, col, hi) in enumerate(bars):
            bx = gx0 + gap + idx * (bw + gap)
            frac = max(0.10, (val - vmin) / (vmax - vmin))
            bh = frac * (gh - 28)
            by = gy0 + gh - bh
            stroke_attr = f' stroke="#E0F2FE" stroke-width="2.2"' if hi else ""
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="8" fill="{fill}"{stroke_attr}/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-12:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="19.5" font-weight="800" fill="{col}">{val:.1f}%</text>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{gy0+gh+28}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{col if hi else TEXT}">{esc(mlbl)}</text>')

    svg = x_shell(
        kicker="OFFICIAL PUBLIC BENCHMARKS · MODEL-TO-MODEL",
        title="How Much Did a 240 MB Loop Improve Qwen3.8?",
        body="\n".join(parts),
        footer_left="Official 80k EvalScope & EvalPlus suites · Base Inkling-2-Mini (3p) measured on mlx-serve 26.11.4",
    )
    render(svg, "x_02_accuracy_battle")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 3: 53%–69% FEWER THINKING TOKENS + 99% MTP SPEED PARITY
# ════════════════════════════════════════════════════════════════════════════
def card_03_latency() -> None:
    parts = []
    parts.append(f'<text x="44" y="130" font-family="{FONT_SANS}" font-size="19" fill="{MUTED}">Latent passes compress verbose Chain-of-Thought while calibrated BF16 MTP preserves decode speed.</text>')

    px, py, pw, ph = 44, 154, 1112, 370
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    parts.append(f'<rect x="{px+28}" y="{py+20}" width="16" height="16" rx="4" fill="{C_BASE_FILL}"/>')
    parts.append(f'<text x="{px+52}" y="{py+33}" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{MUTED}">Qwen3.8-27B Base (T=1 · Mean Output Tokens)</text>')
    parts.append(f'<rect x="{px+446}" y="{py+20}" width="16" height="16" rx="4" fill="{C_GREEN}"/>')
    parts.append(f'<text x="{px+470}" y="{py+33}" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{C_GREEN}">Looped Qwen3.8 v3 (T=2 · Mean Output Tokens)</text>')

    rows = [
        ("MMLU-Pro (500)", "4,968 tok", "1,542 tok", 1542 / 4968, "-69% TOKENS", "+1.0 pp at T=3 · caps 23→0"),
        ("HumanEval+ Think", "1,878 tok", "642 tok", 642 / 1878, "-66% TOKENS", "+1.2 pp T=3 (640t) · Ink: med"),
        ("LiveCodeBench v6", "31,566 tok", "13,147 tok", 13147 / 31566, "-58% TOKENS", "T=3: 15.1k · Ink: 23.2k tok"),
        ("AIME 2024 (80k)", "20,184 tok", "9,526 tok", 9526 / 20184, "-53% TOKENS", "96.7% · Ink AIME25: 17.2k tok"),
    ]

    bar_x = px + 266
    bar_max = 480
    badge_x = px + 868

    for idx, (name, s1, s2, ratio, speed, note) in enumerate(rows):
        ry = py + 76 + idx * 74
        if idx > 0:
            parts.append(f'<line x1="{px+24}" y1="{ry-16}" x2="{px+pw-24}" y2="{ry-16}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{px+28}" y="{ry+14}" font-family="{FONT_SANS}" font-size="19.5" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{px+28}" y="{ry+35}" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">{esc(note)}</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry-2}" width="{bar_max}" height="18" rx="5" fill="{C_BASE_FILL}"/>')
        parts.append(f'<text x="{bar_x + bar_max + 12}" y="{ry+12}" font-family="{FONT_MONO}" font-size="14" font-weight="600" fill="{C_BASE}">{esc(s1)}</text>')

        w2 = max(22, bar_max * ratio)
        parts.append(f'<rect x="{bar_x}" y="{ry+22}" width="{w2:.1f}" height="22" rx="5" fill="url(#greenBar)"/>')
        parts.append(f'<text x="{bar_x + w2 + 12:.1f}" y="{ry+39}" font-family="{FONT_MONO}" font-size="15.5" font-weight="800" fill="{C_GREEN}">{esc(s2)}</text>')

        parts.append(f'<rect x="{badge_x}" y="{ry+2}" width="214" height="38" rx="19" fill="#064E3B" stroke="{C_GREEN}" stroke-opacity="0.7" stroke-width="1.4"/>')
        parts.append(f'<text x="{badge_x + 107}" y="{ry+27}" text-anchor="middle" font-family="{FONT_MONO}" font-size="15.5" font-weight="800" fill="{C_GREEN}">{esc(speed)}</text>')

    parts.append(f'<rect x="44" y="542" width="1112" height="56" rx="12" fill="#0B2236" stroke="#0EA5E9" stroke-opacity="0.55" stroke-width="1.3"/>')
    parts.append(f'<text x="{W/2:.1f}" y="576" text-anchor="middle" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{TEXT}">Calibrated MTP keeps T=2 at <tspan fill="{C_T2}">36.7 tok/s</tspan> (vs <tspan fill="{C_BASE}">37.1</tspan>) — completing all 10 suites <tspan fill="{C_GREEN}">3.7× faster</tspan> on H200.</text>')

    svg = x_shell(
        kicker="INKLING-STYLE LATENT EFFICIENCY + CALIBRATED MTP",
        title="More Latent Depth = Half the Surface Tokens",
        body="\n".join(parts),
        footer_left="Official 80k EvalScope token counts · Apple M5 Max B=1 MTP decode (3.57 accepts/round)",
    )
    render(svg, "x_03_faster_not_slower")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 4: LIVECODEBENCH T=3 SCALING + OPEN ECOSYSTEM (HF / MLX-SERVE / VLLM)
# ════════════════════════════════════════════════════════════════════════════
def card_04_t3_scaling() -> None:
    parts = []
    parts.append(f'<text x="44" y="130" font-family="{FONT_SANS}" font-size="19" fill="{MUTED}">Dial recurrent depth at runtime (T=1/2/3) — and run anywhere via HuggingFace, mlx-serve &amp; vLLM.</text>')

    lx, ly, lw, lh = 44, 156, 686, 442
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx+26}" y="{ly+38}" font-family="{FONT_SANS}" font-size="22" font-weight="700" fill="{TEXT}">LiveCodeBench v6 (80k) — Runtime Depth Scaling</text>')
    parts.append(f'<text x="{lx+26}" y="{ly+62}" font-family="{FONT_MONO}" font-size="13" fill="{MUTED}">n=175 · T=3 jumps +6.3 pp at -52% tokens vs Base Qwen3.8</text>')

    gx0, gy0, gw, gh = lx + 74, ly + 106, 566, 250
    ymin, ymax = 70.0, 85.0

    def map_y(v: float) -> float:
        return gy0 + gh - (v - ymin) / (ymax - ymin) * gh

    for tick in [70, 75, 80, 85]:
        yy = map_y(tick)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{gx0-12}" y="{yy+5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="13" fill="{SUBTLE}">{tick}%</text>')

    # Inkling line
    y_ink = map_y(82.3)
    parts.append(f'<line x1="{gx0}" y1="{y_ink:.1f}" x2="{gx0+gw}" y2="{y_ink:.1f}" stroke="{C_INK}" stroke-width="2" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{gx0+10}" y="{y_ink-8:.1f}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_INK}">Inkling-2-Mini (3p MoE): 82.3% (23.2k tok)</text>')

    pts = [
        (gx0 + 78, 72.6, "Base (T=1)", "31.6k tok", C_BASE, ""),
        (gx0 + gw / 2, 73.1, "Looped T=2", "13.1k tok", C_T2, "-58% tok"),
        (gx0 + gw - 78, 78.9, "Looped T=3", "15.1k tok", C_T3, "+6.3 pp"),
    ]

    area_d = f"M {pts[0][0]:.1f},{map_y(pts[0][1]):.1f} L {pts[1][0]:.1f},{map_y(pts[1][1]):.1f} L {pts[2][0]:.1f},{map_y(pts[2][1]):.1f} L {pts[2][0]:.1f},{gy0+gh:.1f} L {pts[0][0]:.1f},{gy0+gh:.1f} Z"
    parts.append(f'<path d="{area_d}" fill="{C_T3}" fill-opacity="0.14"/>')
    parts.append(f'<line x1="{pts[0][0]:.1f}" y1="{map_y(pts[0][1]):.1f}" x2="{pts[1][0]:.1f}" y2="{map_y(pts[1][1]):.1f}" stroke="{C_T2}" stroke-width="5.5" stroke-linecap="round"/>')
    parts.append(f'<line x1="{pts[1][0]:.1f}" y1="{map_y(pts[1][1]):.1f}" x2="{pts[2][0]:.1f}" y2="{map_y(pts[2][1]):.1f}" stroke="{C_T3}" stroke-width="5.5" stroke-linecap="round"/>')

    for px, val, lbl, frac, col, delta in pts:
        py = map_y(val)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="12.5" fill="{col}" stroke="{BG}" stroke-width="4"/>')
        parts.append(f'<text x="{px:.1f}" y="{py-20:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="22" font-weight="800" fill="{col}">{val:.1f}%</text>')
        if delta:
            parts.append(f'<text x="{px:.1f}" y="{py-44:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C_GREEN}">{esc(delta)}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy0+gh+28}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy0+gh+49}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{SUBTLE}">{esc(frac)}</text>')

    rx, ry, rw, rh = 752, 156, 404, 442
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx+24}" y="{ry+38}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" letter-spacing="1.2" fill="{C_T2}">RUN IT TODAY (APACHE 2.0)</text>')

    modes = [
        (C_T2, "#0B2438", "HUGGING FACE WEIGHTS", "~1.0 GB Drop-In Overlay", "sliderforthewin/Looped-Qwen3.8-27B", "240 MB loop + 810 MB BF16 MTP"),
        (C_GREEN, "#062B25", "MLX-SERVE PLUGIN", "Zero-Fork Apple Silicon", "mlx-serve plugin install (.dylib)", "36.7 tok/s on M5 Max + MTP"),
        (C_T3, "#1D143B", "VLLM PLUGIN", "Zero-Fork CUDA / H200", "pip install vllm-looped-qwen38", "46× faster batch eval"),
    ]
    for idx, (col, bg_c, badge, title, l1, l2) in enumerate(modes):
        by = ry + 60 + idx * 120
        parts.append(f'<rect x="{rx+22}" y="{by}" width="{rw-44}" height="104" rx="12" fill="{bg_c}" stroke="{col}" stroke-opacity="0.55" stroke-width="1.4"/>')
        parts.append(f'<text x="{rx+38}" y="{by+25}" font-family="{FONT_MONO}" font-size="12" font-weight="800" fill="{col}">{esc(badge)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+49}" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{TEXT}">{esc(title)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+72}" font-family="{FONT_MONO}" font-size="12.5" fill="{MUTED}">{esc(l1)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+91}" font-family="{FONT_MONO}" font-size="12.5" fill="{C_GREEN}">{esc(l2)}</text>')

    svg = x_shell(
        kicker="RUNTIME DEPTH SCALING + ZERO-FORK PLUGINS",
        title="Dial Up to T=3 & Run on Mac or CUDA",
        body="\n".join(parts),
        footer_left="v3.1 + LoopCD (ω=0.15) lifts T=3 another +3.2 pp across 314 items · Full code & JSONLs open",
    )
    render(svg, "x_04_t3_math_scaling")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 5: LIVECODEBENCH v6 LIFT — BASELINE -> LOOPED -> + LOOPCD-HIDDEN
# ════════════════════════════════════════════════════════════════════════════
def card_05_livecodebench_loopcd() -> None:
    parts = []
    parts.append(
        f'<text x="44" y="128" font-family="{FONT_SANS}" font-size="18.5" fill="#CBD5E1">'
        f'Free LoopCD-Hidden extrapolation (arXiv:2610.02185) stacks another +3.3 to +10.0 pts onto latent looping.</text>'
    )

    # Left panel: v3.1 24k paired staircase (Stock -> 3p -> 2p+CD -> 3p+CD)
    lx, ly, lw, lh = 44, 152, 588, 376
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+36}" font-family="{FONT_SANS}" font-size="21.5" font-weight="800" fill="{TEXT}">LiveCodeBench v6 — 24k Paired Lift</text>')
    parts.append(f'<text x="{lx+24}" y="{ly+59}" font-family="{FONT_MONO}" font-size="12.5" fill="#CBD5E1">v3.1 (ckpt_200 · 40 probs) · paired seeds · 0 extra FLOPs</text>')

    parts.append(f'<rect x="{lx+24}" y="{ly+73}" width="{lw-48}" height="30" rx="8" fill="#062E26" stroke="{C_GREEN}" stroke-opacity="0.6" stroke-width="1.1"/>')
    parts.append(f'<text x="{lx+lw/2:.1f}" y="{ly+93}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="800" fill="{C_GREEN}">+22.5 pts vs Stock (+9/0)  ·  +10.0 pts from LoopCD (+4/0)</text>')

    gx0, gy0, gw, gh = lx + 30, ly + 138, lw - 60, 186
    parts.append(f'<line x1="{gx0}" y1="{gy0+gh}" x2="{gx0+gw}" y2="{gy0+gh}" stroke="{BORDER}" stroke-width="1.5"/>')
    vmin, vmax = 45.0, 84.0

    bars_left = [
        ("Stock (1p)", "22/40", 55.0, C_BASE_FILL, "#E2E8F0", "", False),
        ("Looped (3p)", "no LoopCD", 67.5, "url(#violetBar)", C_T3, "+12.5 pts", False),
        ("2p + LoopCD", "ω = 0.25", 75.0, "url(#cyanBar)", C_T2, "+20.0 pts", False),
        ("3p + LoopCD ★", "ω = 0.15", 77.5, "url(#greenBar)", C_GREEN, "+22.5 pts", True),
    ]
    bw = 104
    gap = (gw - 4 * bw) / 5
    for i, (lbl, sub, val, fill, col, badge, hi) in enumerate(bars_left):
        bx = gx0 + gap + i * (bw + gap)
        bh = max(18.0, (val - vmin) / (vmax - vmin) * (gh - 26))
        by = gy0 + gh - bh
        stroke_attr = ' stroke="#D1FAE5" stroke-width="2.4"' if hi else (' stroke="#94A3B8" stroke-width="1"' if i == 0 else "")
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="8" fill="{fill}"{stroke_attr}/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-10:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="19.5" font-weight="800" fill="{col}">{val:.1f}%</text>')
        if badge:
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-31:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_GREEN if hi else "#CBD5E1"}">{esc(badge)}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{gy0+gh+22}" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{col if hi else TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{gy0+gh+40}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="#CBD5E1">{esc(sub)}</text>')

    # Right panel: Stratified n=60 (24k LoopCD sweep + 64k v3.1 peak)
    rx, ry, rw, rh = 652, 152, 504, 376
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx+24}" y="{ry+36}" font-family="{FONT_SANS}" font-size="21.5" font-weight="800" fill="{TEXT}">LiveCodeBench v6 — 60-Prob &amp; 80k</text>')
    parts.append(f'<text x="{rx+24}" y="{ry+59}" font-family="{FONT_MONO}" font-size="12.5" fill="#CBD5E1">Same pattern across 24k (+LoopCD), 64k, and 80k full suite</text>')

    # Top horizontal block: 24k paired n=60 (v3 + LoopCD)
    b1y = ry + 78
    parts.append(f'<rect x="{rx+20}" y="{b1y}" width="{rw-40}" height="142" rx="12" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="{rx+36}" y="{b1y+25}" font-family="{FONT_MONO}" font-size="12" font-weight="800" fill="{C_T2}">24K CAP (60 PROBS PAIRED · v3 + LOOPCD)</text>')
    r1_rows = [
        ("Stock Qwen3.8 (1p)", 56.7, C_BASE_FILL, "#E2E8F0", ""),
        ("Looped (2p, ω=0)", 75.0, "url(#cyanBar)", C_T2, "+18.3"),
        ("3p + LoopCD ★", 80.0, "url(#greenBar)", C_GREEN, "+23.3 pts"),
    ]
    for j, (rlbl, rval, rfill, rcol, rdelta) in enumerate(r1_rows):
        yy = b1y + 42 + j * 31
        parts.append(f'<text x="{rx+36}" y="{yy+14}" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{rcol if j==2 else TEXT}">{esc(rlbl)}</text>')
        bx0, bmax = rx + 202, 148
        bw_r = bmax * (rval / 90.0)
        parts.append(f'<rect x="{bx0}" y="{yy+2}" width="{bw_r:.1f}" height="16" rx="4" fill="{rfill}"/>')
        lbl_txt = f"{rval:.1f}% ({rdelta})" if rdelta else f"{rval:.1f}%"
        parts.append(f'<text x="{bx0+bw_r+8:.1f}" y="{yy+15}" font-family="{FONT_MONO}" font-size="12.5" font-weight="800" fill="{rcol}">{esc(lbl_txt)}</text>')

    # Bottom horizontal block: 64k / 80k uncapped
    b2y = ry + 232
    parts.append(f'<rect x="{rx+20}" y="{b2y}" width="{rw-40}" height="126" rx="12" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="{rx+36}" y="{b2y+25}" font-family="{FONT_MONO}" font-size="12" font-weight="800" fill="{C_T3}">64K UNCAPPED (60 PROBS · v3.1 ADAPTER)</text>')
    r2_rows = [
        ("Stock Qwen3.8 (1p)", 73.3, C_BASE_FILL, "#E2E8F0", "24.6k tok"),
        ("Looped v3.1 (2p) ★", 85.0, "url(#violetBar)", C_T3, "+11.7 pts"),
    ]
    for j, (rlbl, rval, rfill, rcol, rdelta) in enumerate(r2_rows):
        yy = b2y + 42 + j * 34
        parts.append(f'<text x="{rx+36}" y="{yy+15}" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{rcol if j==1 else TEXT}">{esc(rlbl)}</text>')
        bx0, bmax = rx + 202, 148
        bw_r = bmax * (rval / 90.0)
        parts.append(f'<rect x="{bx0}" y="{yy+2}" width="{bw_r:.1f}" height="17" rx="4" fill="{rfill}"/>')
        parts.append(f'<text x="{bx0+bw_r+8:.1f}" y="{yy+16}" font-family="{FONT_MONO}" font-size="12.5" font-weight="800" fill="{rcol}">{rval:.1f}% ({esc(rdelta)})</text>')
    parts.append(f'<text x="{rx+36}" y="{b2y+114}" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="{C_GREEN}">Full 175 probs @ 80k: 72.6% Stock → 78.9% (3p, +6.3 pts)</text>')

    # Bottom banner thanking @beamivalice & mlx-serve#1348
    parts.append(f'<rect x="44" y="544" width="1112" height="54" rx="12" fill="#0A1F33" stroke="{C_T2}" stroke-opacity="0.55" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{W/2:.1f}" y="577" text-anchor="middle" font-family="{FONT_SANS}" font-size="17.5" font-weight="700" fill="{TEXT}">'
        f'LoopCD-Hidden (<tspan fill="{C_GREEN}">0 extra FLOPs · 0 extra KV cache</tspan>) · Thanks <tspan fill="{C_T2}">@beamivalice</tspan> (sushi / mlx-serve#1348)</text>'
    )

    svg = x_shell(
        kicker="COMPETITIVE CODING · STOCK vs LOOPED vs +LOOPCD",
        title="LiveCodeBench v6: Loop + LoopCD Lifts Coding Further",
        body="\n".join(parts),
        footer_left="Official Qwen3.8 Thinking config · 3 passes + LoopCD (ω=0.15) is now the default profile",
    )
    render(svg, "x_05_livecodebench_loopcd_lift")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 6: TOKEN REDUCTION WITH LOOPCD + SIMULTANEOUS ACCURACY GAINS
# ════════════════════════════════════════════════════════════════════════════
def card_06_loopcd_token_reduction() -> None:
    parts = []
    parts.append(
        f'<text x="44" y="128" font-family="{FONT_SANS}" font-size="18.5" fill="#CBD5E1">'
        f'Latent looping + LoopCD-Hidden cuts &lt;think&gt; tokens by 50%–90% while simultaneously lifting accuracy.</text>'
    )

    px, py, pw, ph = 44, 150, 1112, 378
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    parts.append(f'<rect x="{px+28}" y="{py+18}" width="16" height="15" rx="4" fill="{C_BASE_FILL}" stroke="#94A3B8" stroke-width="1"/>')
    parts.append(f'<text x="{px+52}" y="{py+30}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="#E2E8F0">Stock Qwen3.8-27B (1 pass · Mean Tokens)</text>')
    parts.append(f'<rect x="{px+420}" y="{py+18}" width="16" height="15" rx="4" fill="{C_GREEN}"/>')
    parts.append(f'<text x="{px+444}" y="{py+30}" font-family="{FONT_SANS}" font-size="15" font-weight="700" fill="{C_GREEN}">Looped + LoopCD-Hidden (Mean Tokens)</text>')

    rows = [
        ("HumanEvalFix (164)", "2,289 tok", "223 tok", 223 / 2289, "-90% TOKENS", "97.0% pass@1 (3p+CD · 10× shorter)"),
        ("MMLU-Pro (150)", "4,580 tok", "1,432 tok", 1432 / 4580, "-69% TOKENS", "86.0% → 89.3% (+3.3 pts · 3p+CD)"),
        ("GPQA Gate-50", "17,250 tok", "5,529 tok", 5529 / 17250, "-68% TOKENS", "68% → 80% (+12 pts w/ LoopCD)"),
        ("LiveCodeBench v6", "27,374 tok", "8,917 tok", 8917 / 27374, "-67% TOKENS", "55.0% → 77.5% (+22.5 pts @ 24k)"),
        ("AIME 2024 & 2025", "18,850 tok", "9,483 tok", 9483 / 18850, "-50% TOKENS", "93.3% AIME 24 · 90.0% AIME 25"),
    ]

    bar_x = px + 332
    bar_max = 408
    badge_x = px + 872

    for idx, (name, s1, s2, ratio, badge, note) in enumerate(rows):
        ry = py + 62 + idx * 62
        if idx > 0:
            parts.append(f'<line x1="{px+24}" y1="{ry-10}" x2="{px+pw-24}" y2="{ry-10}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{px+26}" y="{ry+14}" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{px+26}" y="{ry+34}" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{C_T2}">{esc(note)}</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry-1}" width="{bar_max}" height="15" rx="4" fill="{C_BASE_FILL}"/>')
        parts.append(f'<text x="{bar_x + bar_max + 10}" y="{ry+11}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="#E2E8F0">{esc(s1)}</text>')

        w2 = max(20.0, bar_max * ratio)
        parts.append(f'<rect x="{bar_x}" y="{ry+19}" width="{w2:.1f}" height="18" rx="4" fill="url(#greenBar)"/>')
        parts.append(f'<text x="{bar_x + w2 + 10:.1f}" y="{ry+33}" font-family="{FONT_MONO}" font-size="14" font-weight="800" fill="{C_GREEN}">{esc(s2)}</text>')

        parts.append(f'<rect x="{badge_x}" y="{ry+1}" width="212" height="34" rx="17" fill="#064E3B" stroke="{C_GREEN}" stroke-opacity="0.7" stroke-width="1.3"/>')
        parts.append(f'<text x="{badge_x + 106}" y="{ry+23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14.5" font-weight="800" fill="{C_GREEN}">{esc(badge)}</text>')

    parts.append(f'<rect x="44" y="544" width="1112" height="54" rx="12" fill="#0B2236" stroke="#0EA5E9" stroke-opacity="0.55" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{W/2:.1f}" y="577" text-anchor="middle" font-family="{FONT_SANS}" font-size="17.5" font-weight="700" fill="{TEXT}">'
        f'2×–10× fewer surface tokens + calibrated BF16 MTP (<tspan fill="{C_T2}">36.7 tok/s</tspan>) = <tspan fill="{C_GREEN}">1.3×–4.3× faster</tspan> end-to-end answers.</text>'
    )

    svg = x_shell(
        kicker="LATENT RECURRENCE + LOOPCD-HIDDEN EFFICIENCY",
        title="50%–90% Fewer <think> Tokens — Higher Accuracy",
        body="\n".join(parts),
        footer_left="Paired vLLM BF16 evaluations · LoopCD-Hidden adds 0 FLOPs & trims another 8%–19% tokens on Coding/MMLU",
    )
    render(svg, "x_06_loopcd_token_reduction")


def main() -> None:
    card_01_hook()
    card_02_accuracy()
    card_03_latency()
    card_04_t3_scaling()
    card_05_livecodebench_loopcd()
    card_06_loopcd_token_reduction()
    print("All 6 public-only 16:9 X/Twitter cards generated cleanly.")


if __name__ == "__main__":
    main()
