"""
Build the README results chart from results/benchmark.csv.

Writes results/wait_vs_load_light.svg and results/wait_vs_load_dark.svg
(plain SVG, no dependencies). The README shows the one matching the
viewer's GitHub theme.

Usage:  python scripts/make_chart.py      (run benchmark.py first)
"""
import csv
import os
from html import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "benchmark.csv")
CAPACITY = 0.39          # measured: ~1,390 veh/h clears at most

# Series in fixed slot order (validated palette; see README "Chart" note).
# key = controller name in benchmark.csv
SERIES = [
    ("rl v2 (bucketed)", "Q-learning v2"),
    ("longest-queue",    "Longest queue (rule)"),
    ("fixed",            "Fixed timer"),
    ("rl v1 (original)", "Q-learning v1"),
    ("random",           "Random choice"),
]
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666",
                  grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c",
                 grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]),
}

W, H = 760, 440
L, R, T, B = 60, 190, 108, 56          # plot margins (right side holds end labels)
X0, X1 = 0.10, 0.40
Y0, Y1 = 0, 220
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def load():
    data = {}
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = float(row["density"])
            if d <= X1:
                data.setdefault(row["controller"], []).append(
                    (d, float(row["avg_wait_crossed"])))
    return {k: sorted(v) for k, v in data.items()}


def sx(v):
    return L + (v - X0) / (X1 - X0) * (W - L - R)


def sy(v):
    return T + (1 - (v - Y0) / (Y1 - Y0)) * (H - T - B)


def text(x, y, s, fill, size=12, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')


def build(theme_name, data):
    th = THEMES[theme_name]
    out = []
    # ---- accessible name + data summary
    summary = "; ".join(
        f"{label}: " + ", ".join(f"{w:.0f} s at {d:.2f}/s" for d, w in data[key])
        for key, label in SERIES)
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
               f'viewBox="0 0 {W} {H}" role="img" font-family=\'{FONT}\'>')
    out.append(f"<title>Average wait per vehicle vs arrival rate, five controllers</title>")
    out.append(f"<desc>{escape(summary)}</desc>")
    out.append(f'<rect width="{W}" height="{H}" rx="8" fill="{th["surface"]}"/>')

    # ---- title, subtitle
    out.append(text(L - 40, 30, "Average wait per vehicle (lower is better)", th["ink"], 16, weight=600))
    out.append(text(L - 40, 50, "Mean of 20 one-hour runs per point · identical seeded traffic "
                    "for every controller · queue model", th["ink2"], 12))

    # ---- legend (line-key + name), one row
    lx = L - 40
    for i, (_, label) in enumerate(SERIES):
        c = th["series"][i]
        out.append(f'<line x1="{lx}" y1="72" x2="{lx + 16}" y2="72" stroke="{c}" '
                   f'stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<circle cx="{lx + 8}" cy="72" r="4" fill="{c}" stroke="{th["surface"]}" stroke-width="2"/>')
        out.append(text(lx + 22, 76, label, th["ink2"], 12))
        lx += 22 + len(label) * 6.6 + 20

    # ---- gridlines + y ticks
    for v in range(0, Y1 + 1, 50):
        y = sy(v)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" '
                   f'stroke="{th["axis"] if v == 0 else th["grid"]}" stroke-width="1"/>')
        out.append(text(L - 8, y + 4, f"{v}", th["ink2"], 11, "end"))
    out.append(text(L - 8, T - 10, "seconds", th["ink2"], 11, "end"))

    # ---- x ticks
    for v in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        out.append(text(sx(v), H - B + 18, f"{v:.2f}", th["ink2"], 11, "middle"))
    out.append(text((L + W - R) / 2, H - 14, "Vehicles arriving per second", th["ink2"], 12, "middle"))

    # ---- capacity reference line (dashed, secondary ink, name + number)
    cx = sx(CAPACITY)
    out.append(f'<line x1="{cx:.1f}" y1="{T}" x2="{cx:.1f}" y2="{H - B}" stroke="{th["ink2"]}" '
               f'stroke-width="1.5" stroke-dasharray="6 4"/>')
    out.append(text(cx - 6, sy(165), "capacity", th["ink2"], 11, "end"))
    out.append(text(cx - 6, sy(165) + 14, "≈ 0.39/s", th["ink2"], 11, "end"))

    # ---- lines (draw background series first, story series last)
    for i in reversed(range(len(SERIES))):
        key, _ = SERIES[i]
        c = th["series"][i]
        pts = " ".join(f"{sx(d):.1f},{sy(w):.1f}" for d, w in data[key])
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for d, w in data[key]:
            out.append(f'<circle cx="{sx(d):.1f}" cy="{sy(w):.1f}" r="4" fill="{c}" '
                       f'stroke="{th["surface"]}" stroke-width="2"/>')

    # ---- end labels (ink text; v1 and random end at the same value -> one label)
    ex = W - R + 14
    ends = {key: data[key][-1][1] for key, _ in SERIES}
    labels = [
        (ends["rl v1 (original)"], "Q-learning v1 & random",
         f'{ends["rl v1 (original)"]:.0f} s (no better than chance)'),
        (ends["fixed"], "Fixed timer", f'{ends["fixed"]:.0f} s'),
        (ends["rl v2 (bucketed)"], "Q-learning v2", f'{ends["rl v2 (bucketed)"]:.0f} s'),
        (ends["longest-queue"], "Longest queue", f'{ends["longest-queue"]:.0f} s'),
    ]
    for value, name, num in labels:
        y = sy(value)
        out.append(f'<line x1="{sx(0.35) + 7:.1f}" y1="{y:.1f}" x2="{ex - 4:.1f}" y2="{y:.1f}" '
                   f'stroke="{th["grid"]}" stroke-width="1"/>')
        out.append(text(ex, y - 2, name, th["ink"], 12, weight=600))
        out.append(text(ex, y + 13, num, th["ink2"], 11))

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    data = load()
    for name in THEMES:
        path = os.path.join(ROOT, "results", f"wait_vs_load_{name}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build(name, data))
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
