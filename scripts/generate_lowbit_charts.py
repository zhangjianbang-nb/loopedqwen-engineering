"""Generate publication-grade 2x Retina Twitter cards & depth-scaling line charts
for Low-Bit & Ternary Bonsai Looped Qwen3.8-27B (`v3.1.2`, plugin `0.3.5`).
"""
from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_TW = ROOT / "assets/charts/twitter"
OUT_MAIN = ROOT / "assets/charts"
OUT_TW.mkdir(parents=True, exist_ok=True)
OUT_MAIN.mkdir(parents=True, exist_ok=True)

FONT_SANS = "SF Pro Display, Inter, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, JetBrains Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render(svg: str, out_dir: Path, stem: str, zoom: float = 2.0, copy_to: Path | None = None) -> Path:
    svg_p = out_dir / f"{stem}.svg"
    png_p = out_dir / f"{stem}.png"
    svg_p.write_text(svg)
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_p), "-o", str(png_p)], check=True)
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_p, copy_to)
    print(f"rendered {png_p} ({png_p.stat().st_size // 1024} KB)")
    return png_p


def build_bonsai_twitter_card() -> str:
    W, H = 1200, 675
    rows = [
        ("BF16 Non-Looped (T=1)", "54.0 GB", 44.4, "8/18", "#475569", "#CBD5E1", False),
        ("8-bit Non-Looped (T=1)", "31.3 GB", 44.4, "8/18", "#475569", "#CBD5E1", False),
        ("4-bit Non-Looped (T=1)", "22.5 GB", 38.9, "7/18", "#475569", "#CBD5E1", False),
        ("Bonsai 1.76b Non-Looped", "12.1 GB", 44.4, "8/18", "#334155", "#94A3B8", False),
        ("Bonsai 1.76b Looped T=2+CD", "12–17 GB*", 50.0, "9/18", "url(#greenGrad)", "#34D399", True),
        ("4-bit Looped T=2+CD / T=3+CD", "22.0 GB", 50.0, "9/18", "url(#cyanGrad)", "#38BDF8", False),
        ("8-bit Looped T=4+CD (Ceiling)", "37.0 GB", 66.7, "12/18", "url(#violetGrad)", "#A78BFA", False),
    ]

    bar_svg = []
    y0 = 192
    row_h = 56
    bar_x = 68
    bar_max_w = 395
    for idx, (label, mem, pct, frac, fill, txt_col, highlight) in enumerate(rows):
        y = y0 + idx * row_h
        if highlight:
            bar_svg.append(
                f'<rect x="56" y="{y - 8}" width="548" height="48" rx="10" fill="#064E3B" fill-opacity="0.34" stroke="#34D399" stroke-width="1.5"/>'
            )
        bar_w = int((pct / 70.0) * bar_max_w)
        fw = "700" if highlight else "600"
        lcol = "#ECFDF5" if highlight else "#E2E8F0"
        bar_svg.append(
            f'<text x="{bar_x}" y="{y + 10}" font-family="{FONT_SANS}" font-size="14" font-weight="{fw}" fill="{lcol}">{esc(label)}</text>'
            f'<text x="590" y="{y + 10}" text-anchor="end" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="#94A3B8">{esc(mem)}</text>'
            f'<rect x="{bar_x}" y="{y + 18}" width="{bar_max_w}" height="14" rx="7" fill="#1E293B"/>'
            f'<rect x="{bar_x}" y="{y + 18}" width="{bar_w}" height="14" rx="7" fill="{fill}"/>'
            f'<text x="590" y="{y + 30}" text-anchor="end" font-family="{FONT_MONO}" font-size="13" font-weight="700" fill="{txt_col}">{pct:.1f}% ({frac})</text>'
        )

    cards = [
        ("#34D399", "#064E3B", "12.5 GB Peak RAM", "11.5 GB FREE ON 24 GB MAC",
         "32k context + full MTP ON with Chrome open", "(4-bit fails 24 GB preflight with apps open)"),
        ("#38BDF8", "#0C4A6E", "78% MTP Accept", "+41% FASTER THINK DECODE",
         "Plugin 0.3.5 fixes Bonsai MTP (0% -> 72–79%)", "3/3 optimal solves in 191s (-45% tok vs T=1)"),
        ("#A78BFA", "#2E1065", "6x Concurrent", "18.35 TOK/S IN 12.1 GB RAM",
         "6 simultaneous 16k streams on a 24 GB Mac mini", "Only +1.96 GB extra RAM over c=1 (--kv-quant 8)"),
        ("#FBBF24", "#451A03", "37 / 37 (100%)", "FINISHED-ITEM ACCURACY",
         "24 GB mini: 63.3% AIME 2025 (19/30) & 60% LCB v6", "100% pass on every item under the 12–14k cap"),
    ]
    cards_svg = []
    cy0 = 152
    ch = 112
    cgap = 12
    for i, (accent, bg_tint, big, badge, line1, line2) in enumerate(cards):
        cy = cy0 + i * (ch + cgap)
        cards_svg.append(
            f'<rect x="636" y="{cy}" width="516" height="{ch}" rx="14" fill="#111A2E" stroke="#263759" stroke-width="1.2"/>'
            f'<rect x="636" y="{cy}" width="6" height="{ch}" rx="3" fill="{accent}"/>'
            f'<text x="660" y="{cy + 36}" font-family="{FONT_SANS}" font-size="26" font-weight="800" fill="{accent}">{esc(big)}</text>'
            f'<rect x="910" y="{cy + 14}" width="224" height="24" rx="12" fill="{bg_tint}" stroke="{accent}" stroke-opacity="0.55" stroke-width="1"/>'
            f'<text x="1022" y="{cy + 30}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{accent}">{esc(badge)}</text>'
            f'<text x="660" y="{cy + 68}" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="#F1F5F9">{esc(line1)}</text>'
            f'<text x="660" y="{cy + 91}" font-family="{FONT_SANS}" font-size="13" fill="#94A3B8">{esc(line2)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070C17"/>
      <stop offset="55%" stop-color="#0D1629"/>
      <stop offset="100%" stop-color="#080F1E"/>
    </linearGradient>
    <radialGradient id="glow1" cx="15%" cy="5%" r="55%">
      <stop offset="0%" stop-color="#34D399" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#34D399" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glow2" cx="85%" cy="10%" r="45%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.12"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/><stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/><stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#glow1)"/>
  <rect width="{W}" height="{H}" fill="url(#glow2)"/>

  <!-- Header -->
  <text x="48" y="42" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1.4" fill="#34D399">LOOPED QWEN3.8-27B v3.1.2  ·  ZERO-SHOT ON 1.76-BIT TERNARY BONSAI 2.5 27B</text>
  <text x="48" y="84" font-family="{FONT_SANS}" font-size="34" font-weight="800" fill="#F8FAFC">1.76-Bit Looped Bonsai Beats 8-Bit &amp; BF16 Non-Looped</text>
  <text x="48" y="114" font-family="{FONT_SANS}" font-size="16" fill="#CBD5E1">240 MB recurrent adapter (trained on BF16) plugs zero-shot into Prism's 1.76-bit Hadamard trunk — cutting KL vs 8-bit by -26%</text>

  <!-- Left Panel -->
  <rect x="44" y="140" width="572" height="492" rx="16" fill="#111A2E" fill-opacity="0.92" stroke="#263759" stroke-width="1.2"/>
  <text x="68" y="170" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="#F8FAFC">Hard-18 &lt;think&gt; Score vs. Unified Memory (Identical M2 Max)</text>
  {"".join(bar_svg)}
  <text x="68" y="600" font-family="{FONT_SANS}" font-size="11.5" fill="#94A3B8">*Bonsai Peak RAM: 11.8 GB (--no-mtp), 12.3–13.7 GB (c=1 MTP), 17.1 GB (c=3 burst).</text>
  <text x="68" y="617" font-family="{FONT_SANS}" font-size="11.5" fill="#94A3B8">Hard-18 = 6 LiveCodeBench (Med/Hard) + 6 HumanEval+ Hard + 4 GPQA + 2 AIME25.</text>

  <!-- Right Panel Cards -->
  {"".join(cards_svg)}

  <!-- Footer -->
  <text x="48" y="656" font-family="{FONT_MONO}" font-size="12" fill="#64748B">github.com/jasontitus/loopedqwen (MIT)  ·  mlx-serve plugin v0.3.5  ·  Measured on M2 Max &amp; 24 GB M4 Pro Mac mini</text>
</svg>"""


def build_4bit_twitter_card() -> str:
    W, H = 1200, 675
    metrics = [
        ("Hard-18 Reasoning Score", "38.9%", "50.0%", "+11.1 pp", "Beats 31.3 GB 8-bit Non-Looped (44.4%)!", "#34D399", 0.389 / 0.65, 0.50 / 0.65),
        ("Mean <think> Tokens / Q", "3,314", "2,322", "-30% tokens", "Less spinning out — 3x higher LCB score (1/6 -> 3/6)", "#38BDF8", 3314 / 3800, 2322 / 3800),
        ("Wall-Clock Time / Answer", "206.0 s", "166.4 s", "-19% FASTER", "T=2+CD finishes 18Q in 34.1m vs 47.4m (-28% total wall!)", "#A78BFA", 206.0 / 260, 166.4 / 260),
        ("Peak Unified Memory", "22.54 GB", "21.97 GB", "-0.6 GB RAM", "Same 4-bit weights — 9.4 GB less RAM than 8-bit (31.3 GB)", "#FBBF24", 22.54 / 35, 21.97 / 35),
    ]
    panels = []
    for i, (title, before, after, delta, note, col, f_b, f_a) in enumerate(metrics):
        col_i = i % 2
        row_i = i // 2
        x = 48 + col_i * 562
        y = 148 + row_i * 242
        bw = 474
        wb = int(f_b * bw)
        wa = int(f_a * bw)
        panels.append(
            f'<rect x="{x}" y="{y}" width="542" height="222" rx="16" fill="#111A2E" stroke="#263759" stroke-width="1.3"/>'
            f'<text x="{x + 26}" y="{y + 38}" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="#F8FAFC">{esc(title)}</text>'
            f'<rect x="{x + 372}" y="{y + 16}" width="146" height="30" rx="15" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-width="1.2"/>'
            f'<text x="{x + 445}" y="{y + 36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="800" fill="{col}">{esc(delta)}</text>'
            # Non-looped bar
            f'<text x="{x + 26}" y="{y + 80}" font-family="{FONT_SANS}" font-size="13.5" font-weight="600" fill="#94A3B8">4-bit Non-Looped (T=1)</text>'
            f'<text x="{x + 514}" y="{y + 80}" text-anchor="end" font-family="{FONT_MONO}" font-size="15" font-weight="700" fill="#CBD5E1">{esc(before)}</text>'
            f'<rect x="{x + 26}" y="{y + 90}" width="{bw}" height="16" rx="8" fill="#1E293B"/>'
            f'<rect x="{x + 26}" y="{y + 90}" width="{wb}" height="16" rx="8" fill="#475569"/>'
            # Looped bar
            f'<text x="{x + 26}" y="{y + 138}" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="#F8FAFC">4-bit Looped (+LoopCD)</text>'
            f'<text x="{x + 514}" y="{y + 138}" text-anchor="end" font-family="{FONT_MONO}" font-size="16" font-weight="800" fill="{col}">{esc(after)}</text>'
            f'<rect x="{x + 26}" y="{y + 148}" width="{bw}" height="16" rx="8" fill="#1E293B"/>'
            f'<rect x="{x + 26}" y="{y + 148}" width="{wa}" height="16" rx="8" fill="{col}"/>'
            # Note
            f'<text x="{x + 26}" y="{y + 196}" font-family="{FONT_SANS}" font-size="13" fill="#CBD5E1">{esc(note)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg4" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070C17"/><stop offset="55%" stop-color="#0E172A"/><stop offset="100%" stop-color="#091121"/>
    </linearGradient>
    <radialGradient id="g4" cx="20%" cy="0%" r="55%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.16"/><stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg4)"/>
  <rect width="{W}" height="{H}" fill="url(#g4)"/>
  <text x="48" y="42" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1.4" fill="#38BDF8">MOST POPULAR LOCAL QUANT  ·  SAME 4-BIT WEIGHTS  ·  IDENTICAL M2 MAX</text>
  <text x="48" y="84" font-family="{FONT_SANS}" font-size="34" font-weight="800" fill="#F8FAFC">4-Bit Looped Qwen3.8-27B: Smarter, Faster, Same RAM</text>
  <text x="48" y="114" font-family="{FONT_SANS}" font-size="16" fill="#CBD5E1">Drop-in 240 MB loop adapter + LoopCD beats 31.3 GB 8-bit Non-Looped (44.4% in 258s/q) while running 1.4x–1.6x faster</text>
  {"".join(panels)}
  <text x="48" y="654" font-family="{FONT_MONO}" font-size="12" fill="#64748B">github.com/jasontitus/loopedqwen (MIT · v3.1.2)  ·  1-line Mac install, 0 GB re-download if you already have Qwen3.8-27B</text>
</svg>"""


def build_depth_scaling_lines() -> str:
    W, H = 1200, 790
    xlabels = ["T=1", "T=2", "T=2+CD", "T=3+CD", "T=4", "T=4+CD"]
    series = [
        ("8-bit (33–37 GB)", "#A78BFA", {
            "acc": [44.4, 61.1, 61.1, 55.6, 61.1, 66.7],
            "tok": [3543, 2036, 1911, 2164, 2058, 2175],
            "sec": [278.3, 185.8, 148.6, 173.4, 220.3, 221.7],
            "ram": [32.89, 34.03, 34.38, 35.74, 35.77, 37.02],
        }),
        ("4-bit (22–26 GB)", "#38BDF8", {
            "acc": [38.9, 38.9, 50.0, 50.0, 38.9, 50.0],
            "tok": [3314, 2534, 2478, 2322, 2678, 2808],
            "sec": [198.7, 167.6, 166.4, 153.6, 284.9, 288.0],
            "ram": [22.87, 24.05, 23.68, 21.97, 25.69, 23.79],
        }),
        ("Bonsai 1.76-bit (12–18 GB)", "#34D399", {
            "acc": [44.4, 44.4, 50.0, 44.4, 27.8, 38.9],
            "tok": [3716, 3261, 3356, 2974, 3690, 3400],
            "sec": [182.5, 275.9, 322.1, 265.3, 498.0, 501.5],
            "ram": [12.07, 12.29, 17.09, 13.73, 18.40, 17.00],
        }),
    ]

    def panel(px: int, py: int, pw: int, ph: int, title: str, subtitle: str, key: str,
              ymin: float, ymax: float, yticks: list[float], fmt_y, ref_line: tuple[float, str, str, int] | None = None,
              annot_fn=None) -> str:
        mx0, my0 = px + 64, py + 62
        mx1, my1 = px + pw - 28, py + ph - 44
        gw, gh = mx1 - mx0, my1 - my0

        def gx(i: int) -> float:
            return mx0 + (i / (len(xlabels) - 1)) * gw

        def gy(v: float) -> float:
            return my1 - ((v - ymin) / (ymax - ymin)) * gh

        parts = [
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="#111A2E" stroke="#263759" stroke-width="1.2"/>',
            f'<text x="{px + 20}" y="{py + 28}" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="#F8FAFC">{esc(title)}</text>',
            f'<text x="{px + 20}" y="{py + 46}" font-family="{FONT_SANS}" font-size="12" fill="#94A3B8">{esc(subtitle)}</text>',
        ]
        for yt in yticks:
            y = gy(yt)
            parts.append(
                f'<line x1="{mx0}" y1="{y:.1f}" x2="{mx1}" y2="{y:.1f}" stroke="#1E2D4D" stroke-width="1"/>'
                f'<text x="{mx0 - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="#94A3B8">{esc(fmt_y(yt))}</text>'
            )
        for i, xl in enumerate(xlabels):
            x = gx(i)
            parts.append(
                f'<line x1="{x:.1f}" y1="{my0}" x2="{x:.1f}" y2="{my1}" stroke="#1E2D4D" stroke-width="0.8" stroke-dasharray="3,4"/>'
                f'<text x="{x:.1f}" y="{my1 + 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="600" fill="#CBD5E1">{esc(xl)}</text>'
            )
        if ref_line is not None:
            rv, rlabel, align, rdy = ref_line
            ry = gy(rv)
            rx = mx0 + 8 if align == "start" else mx1 - 4
            parts.append(
                f'<line x1="{mx0}" y1="{ry:.1f}" x2="{mx1}" y2="{ry:.1f}" stroke="#FBBF24" stroke-width="1.2" stroke-dasharray="6,4" stroke-opacity="0.85"/>'
                f'<text x="{rx}" y="{ry + rdy:.1f}" text-anchor="{align}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" fill="#FBBF24">{esc(rlabel)}</text>'
            )
        for sname, col, data in series:
            vals = data[key]
            pts = " ".join(f"{gx(i):.1f},{gy(v):.1f}" for i, v in enumerate(vals))
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="{pts}"/>')
            for i, v in enumerate(vals):
                x, y = gx(i), gy(v)
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="#0B1120" stroke="{col}" stroke-width="2.6"/>')
                if annot_fn:
                    lbl = annot_fn(sname, i, v)
                    if lbl is not None:
                        dx, dy, txt = lbl
                        parts.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{col}">{esc(txt)}</text>')
        return "".join(parts)

    def ann_acc(s, i, v):
        if s.startswith("8-bit") and i in (2, 5):
            return (0, -11, f"{v:.1f}%")
        if s.startswith("4-bit") and i in (0, 5):
            return (14 if i == 0 else 0, 17 if i == 0 else -11, f"{v:.1f}%")
        if s.startswith("Bonsai") and i in (2, 4, 5):
            return (0, -11 if i == 2 else 17, f"{v:.1f}%")
        return None

    def ann_tok(s, i, v):
        if s.startswith("8-bit") and i in (2, 5):
            return (0, 17, f"{v:,}")
        if s.startswith("4-bit") and i in (0, 3):
            return (-2 if i == 0 else 0, 18 if i == 0 else -11, f"{v:,}")
        if s.startswith("Bonsai") and i in (0, 3):
            return (16 if i == 0 else 0, -11, f"{v:,}")
        return None

    def ann_sec(s, i, v):
        if s.startswith("8-bit") and i in (0, 2, 5):
            return (12 if i == 0 else 0, -11 if i == 0 else 17, f"{v:.0f}s")
        if s.startswith("4-bit") and i in (3, 5):
            return (0, 17 if i == 3 else -11, f"{v:.0f}s")
        if s.startswith("Bonsai") and i in (0, 2, 5):
            return (12 if i == 0 else 0, 17 if i == 0 else -11, f"{v:.0f}s")
        return None

    def ann_ram(s, i, v):
        if i in (0, 5):
            dx = 14 if i == 0 else -4
            dy = -11 if not s.startswith("Bonsai") else 17
            return (dx, dy, f"{v:.1f}G")
        return None

    p1 = panel(44, 146, 546, 290, "Hard-18 <think> Accuracy (%) by Loop Depth",
               "LoopCD adds +11.1 pp on 4-bit at every depth; Bonsai peaks at T=2+CD (50.0%)",
               "acc", 20, 75, [25, 35, 45, 55, 65, 75], lambda y: f"{int(y)}%",
               ref_line=(44.4, "BF16/8b T=1 (44.4%)", "start", -8), annot_fn=ann_acc)
    p2 = panel(610, 146, 546, 290, "Mean <think> Tokens per Question (Lower = Better)",
               "8-bit drops -46% (1,911t), 4-bit drops -30% (2,322t), Bonsai drops -20% (2,974t)",
               "tok", 1500, 4200, [1500, 2000, 2500, 3000, 3500, 4000], lambda y: f"{int(y):,}",
               annot_fn=ann_tok)
    p3 = panel(44, 456, 546, 290, "Single-Stream Wall Time / Question (Lower = Faster)",
               "8-bit (-47%) & 4-bit (-23%) finish FASTER when looped; Bonsai pays fwht overhead",
               "sec", 100, 560, [100, 200, 300, 400, 500], lambda y: f"{int(y)}s",
               annot_fn=ann_sec)
    p4 = panel(610, 456, 546, 290, "Peak Unified Memory (GB, macOS phys_footprint)",
               "Bonsai runs on 16–24 GB Macs (11.8 GB --no-mtp); 4-bit needs 32 GB; 8-bit 48 GB+",
               "ram", 8, 43, [12, 16, 24, 32, 40], lambda y: f"{int(y)}G",
               ref_line=(24.0, "24 GB Mac Unified RAM Ceiling", "start", 14), annot_fn=ann_ram)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bgL" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070C17"/><stop offset="55%" stop-color="#0D1629"/><stop offset="100%" stop-color="#080F1E"/>
    </linearGradient>
    <radialGradient id="gL" cx="50%" cy="0%" r="60%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.14"/><stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bgL)"/>
  <rect width="{W}" height="{H}" fill="url(#gL)"/>

  <text x="44" y="38" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1.4" fill="#A78BFA">COMPLETE 18-CELL DEPTH x LOOPCD GRID  ·  IDENTICAL M2 MAX HARDWARE  ·  PLUGIN v0.3.5</text>
  <text x="44" y="75" font-family="{FONT_SANS}" font-size="27.5" font-weight="800" fill="#F8FAFC">Looped Qwen3.8-27B Across Precision Tiers: 8-Bit vs. 4-Bit vs. 1.76-Bit Bonsai</text>
  <text x="44" y="103" font-family="{FONT_SANS}" font-size="15" fill="#CBD5E1">Optimal depth scales with precision: T=2+CD peaks on 1.76-bit Bonsai (50%), T=2+CD/T=3+CD win 4-bit (50%), T=4+CD hits 66.7% on 8-bit</text>

  <!-- Legend -->
  <g transform="translate(44, 118)">
    <circle cx="8" cy="8" r="5" fill="#A78BFA"/><text x="20" y="12.5" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="#E9D5FF">8-bit (33–37 GB)</text>
    <circle cx="178" cy="8" r="5" fill="#38BDF8"/><text x="190" y="12.5" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="#BAE6FD">4-bit (22–26 GB)</text>
    <circle cx="348" cy="8" r="5" fill="#34D399"/><text x="360" y="12.5" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="#A7F3D0">Bonsai 1.76-bit Ternary (12–18 GB)</text>
    <text x="1112" y="12.5" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="#94A3B8">CD = LoopCD-Hidden (w=0.25@T=2, w=0.15@T>=3)</text>
  </g>

  {p1}{p2}{p3}{p4}

  <text x="44" y="772" font-family="{FONT_MONO}" font-size="12" fill="#64748B">github.com/jasontitus/loopedqwen (MIT · v3.1.2)  ·  Hard-18 = 6 LCB (Med/Hard) + 6 HumanEval+ Hard + 4 GPQA Diamond + 2 AIME 2025</text>
</svg>"""


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--copy-dir", default=None, help="Optional extra directory to mirror rendered PNGs into")
    args = ap.parse_args()
    extra = Path(args.copy_dir).expanduser().resolve() if args.copy_dir else None

    render(build_bonsai_twitter_card(), OUT_TW, "x_07_bonsai_low_memory_hero", 2.0, (extra / "x_07_bonsai_low_memory_hero.png") if extra else None)
    render(build_4bit_twitter_card(), OUT_TW, "x_08_4bit_looped_vs_nonlooped", 2.0, (extra / "x_08_4bit_looped_vs_nonlooped.png") if extra else None)
    p_lines = render(build_depth_scaling_lines(), OUT_MAIN, "06_lowbit_depth_scaling_lines", 2.0, (extra / "06_lowbit_depth_scaling_lines.png") if extra else None)
    shutil.copy2(p_lines, OUT_TW / "x_09_depth_scaling_by_quant.png")
    shutil.copy2(OUT_MAIN / "06_lowbit_depth_scaling_lines.svg", OUT_TW / "x_09_depth_scaling_by_quant.svg")


if __name__ == "__main__":
    main()
