"""Plot measured changes vs each unmasked index, with paired quality intervals."""

import json
from html import escape
from pathlib import Path


def chart(summary):
    names = {
        "csrv2_released": "Released CSRv2",
        "csrv2_linear": "CSRv2-linear",
        "linear_splade": "Latent SPLADE",
    }
    cases = summary["cases"]
    assert summary["status"] == "complete" and len(cases) == 9
    colors = ["#BA501B", "#007369"]
    ink = "#182737"
    mid = "#42596B"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="670" viewBox="0 0 1160 670" role="img">',
        "<title>Index size, search time and MRR changes from masking 100 frequent features</title>",
        "<desc>Changes are relative to the unmasked model and budget. Negative values mean smaller indexes, shorter times or lower quality.</desc>",
        '<rect width="1160" height="670" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def txt(x, y, s, size=15, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def line(x, y, x1, y1, color, width=1):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{width}"/>'
        )

    def mark(x, y, j):
        if j == 0:
            out.append(f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="{colors[j]}"/>')
        else:
            out.append(f'<circle cx="{x}" cy="{y}" r="5.6" fill="{colors[j]}"/>')

    txt(24, 36, "Masking the 100 most frequent features", 24, ink, 700)
    txt(24, 63, "MS MARCO 1M  ·  Change from the unmasked index at each budget", 16, mid)
    for j, (x, label) in enumerate([(738, "Drop after TopK"), (929, "Replace before TopK")]):
        mark(x, 34, j)
        txt(x + 13, 39, label, 15, colors[j], 700)
    for i in [0, 2]:
        out.append(
            f'<rect x="14" y="{146 + i * 147}" width="1132" height="147" rx="3" fill="#F2F6F8"/>'
        )
    txt(24, 110, "Model", 16, ink, 700)
    txt(198, 110, "k", 16, ink, 700, "end")
    for i, c in enumerate(cases):
        y = 171 + i * 49
        if i % 3 == 1:
            txt(24, y + 5, names[c["model"]], 15, ink, 700)
        txt(198, y + 5, c["k"], 15, mid, 500, "end")
    columns = [
        ("Index size", "index_bytes_pct_change", 236, 478, True),
        ("Median search time", "median_us_pct_change", 547, 815, True),
        ("MRR@10 points", "mrr10_delta", 885, 1125, False),
    ]
    for title, key, left, right, pct in columns:
        measures = []
        for c in cases:
            for j, mode in enumerate(["hub_drop", "hub_replace"]):
                r = c["timing"][mode]
                v = r[key]
                lo, hi = (v, v) if pct else r["mrr10_delta_ci95"]
                measures.append((j, v, lo, hi))
        low = min(0, min(m[2] for m in measures))
        high = max(0, max(m[3] for m in measures))
        step = next(
            i for i in [0.2, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100] if (high - low) / i <= 4.2
        )
        import math

        a, b = math.floor(low / step), math.ceil(high / step)

        def x(v):
            return left + (right - left) * (v - a * step) / (step * (b - a))

        txt((left + right) / 2, 110, title, 16, ink, 700, "middle")
        for tick in range(a, b + 1):
            t = tick * step
            pos = x(t)
            line(pos, 146, pos, 587, "#BCCAD3" if t else "#657B8B", 0.9 if t else 1.6)
            txt(pos, 135, f"{t:g}".replace("-", "−") + ("%" if pct else ""), 13, mid, 400, "middle")
        for i, (j, val, lo, hi) in enumerate(measures):
            y = 171 + (i // 2) * 49 + (-8 if j == 0 else 8)
            if pct:
                line(x(0), y, x(val), y, colors[j], 2.2)
            else:
                line(x(lo), y, x(hi), y, colors[j], 1.7)
                for end in (lo, hi):
                    line(x(end), y - 3, x(end), y + 3, colors[j], 1.5)
            mark(x(val), y, j)
    txt(
        24,
        618,
        "Left of zero means a smaller index, faster search or lower retrieval quality. Whiskers show paired 95% query bootstrap intervals.",
        14,
        mid,
    )
    txt(
        24,
        644,
        "Exact CPU search  ·  512 timed queries, three passes  ·  Quality on all 6,980 queries  ·  No encoder time",
        14,
        mid,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    summary = json.loads(Path("results/E12/transfer/summary.json").read_text())
    Path("docs/reproduction/E12_transfer_effects.svg").write_text(chart(summary))
