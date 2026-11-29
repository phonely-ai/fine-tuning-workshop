"""Self-contained HTML pages (no external CSS or JS): the projector leaderboard and the admin dashboard."""

from __future__ import annotations

import hashlib
import math
from html import escape
from typing import Any

_BASE_CSS = """
:root { --bg:#0f1420; --panel:#1a2233; --ink:#f2f5fa; --muted:#9aa6bd; --accent:#ffb547; --good:#5fd38d;
        --bad:#ff6b6b; --line:#2b3650; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
h1 { margin:0; font-weight:700; }
.muted { color:var(--muted); }
table { border-collapse:collapse; width:100%; }
th, td { text-align:left; padding:.35em .6em; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--muted); font-weight:600; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
"""

_LEADERBOARD_CSS = """
body { padding:1vw 1.8vw; font-size:clamp(16px, 1.3vw, 34px); }
header { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:.5em; gap:1em;
         flex-wrap:wrap; }
h1 { font-size:2em; }
h2 { font-size:1.15em; margin:0 0 .4em; color:var(--accent); }
.metric { color:var(--accent); }
.layout { display:grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap:1em; align-items:start; }
@media (max-width: 900px) { .layout { grid-template-columns:1fr; } }
.side { display:grid; gap:1em; }
.card { background:var(--panel); border-radius:.5em; padding:.6em .8em; }
.plot > svg { width:100%; height:auto; display:block; }
.legend { display:flex; flex-wrap:wrap; gap:.3em 1.2em; margin-top:.3em; }
.legend span { white-space:nowrap; }
.legend svg { width:.9em; height:.9em; vertical-align:-.05em; margin-right:.3em; }
.tables { display:grid; grid-template-columns:repeat(auto-fill, minmax(12em, 1fr)); gap:0 1.4em; font-size:.9em; }
.trow { display:flex; justify-content:space-between; gap:.5em; padding:.08em 0; border-bottom:1px solid var(--line);
        white-space:nowrap; }
.trow > span:first-child { min-width:0; overflow:hidden; text-overflow:ellipsis; }
td.recipe { white-space:normal; overflow-wrap:anywhere; }  /* long names wrap at their hyphens, so no column is pushed out of view */
th { vertical-align:bottom; }
th, td { padding:.25em .5em; }
.who { font-weight:600; }
.what { color:var(--muted); font-size:.75em; }
.score { font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap; }
.q { margin-bottom:.5em; }
.q h3 { margin:0 0 .2em; font-size:1em; }
.bar { display:grid; grid-template-columns: 7em 1fr 2.2em; align-items:center; gap:.4em; font-size:.8em; line-height:1.2; }
.bar .lab { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.bar .fill { height:.8em; background:#3987e5; border-radius:0 4px 4px 0; min-width:2px; }
.empty { color:var(--muted); padding:1em 0; }
.switch { display:flex; gap:.3em; flex-wrap:wrap; align-items:baseline; font-size:.85em; }
.switch a { color:var(--muted); text-decoration:none; padding:.1em .5em; border:1px solid var(--line);
            border-radius:1em; }
.switch a.on { color:#111; background:var(--accent); border-color:var(--accent); font-weight:700; }
.main { display:grid; gap:1em; }
td.grp { white-space:nowrap; }
.pv td, .pv th { font-size:.85em; }
td.trap { color:var(--bad); font-weight:700; }
.card { min-width:0; overflow-x:auto; }
.fx th, .ds th { white-space:normal; vertical-align:bottom; }
.fx th, .fx td { font-size:.85em; }
.ds td, .ds th { font-size:.78em; }
.ds td.grp { white-space:normal; }
.rng { display:block; font-size:.85em; color:var(--muted); white-space:nowrap; }
.bad { color:var(--bad); }
"""

# Group identity on the charts: colour plus marker shape (the shape keeps groups apart for
# colour-blind readers). Dark-surface steps of a categorical palette; groups past the eighth, and
# "custom" (people's own data), share a grey "other".
_RECIPE_STYLES = (("#3987e5", "circle"), ("#c98500", "square"), ("#199e70", "triangle"), ("#d55181", "diamond"),
                  ("#8a6ee0", "square"), ("#e0603a", "circle"), ("#2fb4c8", "diamond"), ("#b0b437", "triangle"))
_OTHER_STYLE = ("#9aa6bd", "cross")
BY_LABELS = {"design": "design", "keep": "which calls", "labels": "labels", "rules": "rules", "size": "size"}

_ADMIN_CSS = """
body { padding:16px 24px; font-size:14px; }
h1 { font-size:22px; margin-bottom:4px; }
h2 { font-size:16px; margin:22px 0 6px; color:var(--accent); }
.tiles { display:flex; gap:12px; flex-wrap:wrap; margin-top:12px; }
.tile { background:var(--panel); border-radius:6px; padding:10px 14px; min-width:130px; }
.tile b { display:block; font-size:24px; }
.ok { color:var(--good); } .bad { color:var(--bad); }
code { font-size:12px; }
"""


def _page(title: str, css: str, body: str, refresh_s: int | None = 5, refresh_url: str = "") -> str:
    target = f"; url={escape(refresh_url)}" if refresh_url else ""
    refresh = f"<meta http-equiv='refresh' content='{refresh_s}{target}'>" if refresh_s else ""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"{refresh}"
        f"<title>{escape(title)}</title><style>{_BASE_CSS}{css}</style></head>"
        f"<body>{body}</body></html>"
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _recipe_styles(order: list[str]) -> dict[str, tuple[str, str]]:
    known = [r for r in order if r != "custom"]
    styles = {r: (_RECIPE_STYLES[i] if i < len(_RECIPE_STYLES) else _OTHER_STYLE) for i, r in enumerate(known)}
    if "custom" in order:
        styles["custom"] = _OTHER_STYLE
    return styles


def _marker(shape: str, x: float, y: float, r: float, colour: str, ring: str) -> str:
    """One scatter marker, ringed in the surface colour so overlapping points stay separate."""
    style = f"fill='{colour}' stroke='{ring}' stroke-width='2'"
    if shape == "square":
        return f"<rect x='{x - r:.1f}' y='{y - r:.1f}' width='{2 * r:.1f}' height='{2 * r:.1f}' rx='2' {style}/>"
    if shape == "triangle":
        pts = f"{x:.1f},{y - 1.2 * r:.1f} {x + 1.1 * r:.1f},{y + 0.8 * r:.1f} {x - 1.1 * r:.1f},{y + 0.8 * r:.1f}"
        return f"<polygon points='{pts}' {style}/>"
    if shape == "diamond":
        pts = f"{x:.1f},{y - 1.25 * r:.1f} {x + 1.25 * r:.1f},{y:.1f} {x:.1f},{y + 1.25 * r:.1f} {x - 1.25 * r:.1f},{y:.1f}"
        return f"<polygon points='{pts}' {style}/>"
    if shape == "cross":
        d = r * 0.9
        return (f"<path d='M{x - d:.1f},{y - d:.1f}L{x + d:.1f},{y + d:.1f}M{x - d:.1f},{y + d:.1f}L{x + d:.1f},{y - d:.1f}'"
                f" stroke='{colour}' stroke-width='3' stroke-linecap='round'/>")
    return f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.1f}' {style}/>"


def _ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values covering [lo, hi]: at least two, distinct, even when the range is empty."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        lo, hi = -1.0, 1.0
    if not hi - lo > max(abs(lo), abs(hi)) * 1e-9:  # an empty (or rounded-away) range gets one of its own
        mid = (lo + hi) / 2
        lo, hi = mid - max(abs(mid) * 0.1, 1.0), mid + max(abs(mid) * 0.1, 1.0)
    span = hi - lo
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    ticks = [round(i * step, 10) for i in range(first, max(last, first + 1) + 1)]
    return ticks if ticks[-1] > ticks[0] else [lo, hi]


def _axis(values: list[float]) -> list[float]:
    """Ticks for a chart axis over these values, padded so points do not sit on the frame. All values
    equal (a collapsed axis) get a range of their own."""
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.08 if hi - lo > max(abs(lo), abs(hi)) * 1e-9 else max(abs(hi) * 0.1, 1.0)
    return _ticks(lo - pad, hi + pad)


def _scatter_svg(points: list[dict[str, Any]], styles: dict[str, tuple[str, str]]) -> str:
    """Inline SVG: x = $ per call (standard calls), y = $ per call after the rule change, one point per person."""
    w, h = 800, 360
    left, right, top, bottom = 96, 16, 14, 60
    # Pad the range so points do not sit on the frame; a single value gets a range of its own.
    tx, ty = _axis([p["x"] for p in points]), _axis([p["y"] for p in points])
    x0, x1, y0, y1 = tx[0], tx[-1], ty[0], ty[-1]
    pw, ph = w - left - right, h - top - bottom

    def sx(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * pw

    def sy(v: float) -> float:
        return top + ph - (v - y0) / (y1 - y0) * ph

    ink, muted, line, panel = "#f2f5fa", "#9aa6bd", "#2b3650", "#1a2233"
    parts = [(f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Each person: dollars per call on standard calls "
             f"against dollars per call after the rule change'>")]
    for v in tx:
        parts.append(f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{top}' y2='{top + ph}' stroke='{line}'/>")
        parts.append(f"<text x='{sx(v):.1f}' y='{top + ph + 26}' fill='{muted}' font-size='20' "
                     f"text-anchor='middle'>{v:g}</text>")
    for v in ty:
        parts.append(f"<line x1='{left}' x2='{left + pw}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='{line}'/>")
        parts.append(f"<text x='{left - 10}' y='{sy(v) + 7:.1f}' fill='{muted}' font-size='20' "
                     f"text-anchor='end'>{v:g}</text>")
    # Points on this dashed line score the same before and after the rule change.
    a, b = max(x0, y0), min(x1, y1)
    if a < b:
        parts.append(f"<line x1='{sx(a):.1f}' y1='{sy(a):.1f}' x2='{sx(b):.1f}' y2='{sy(b):.1f}' stroke='{muted}' "
                     "stroke-width='1.5' stroke-dasharray='6 6'/>")
    parts.append(f"<text x='{left + pw / 2:.1f}' y='{h - 8}' fill='{ink}' font-size='21' text-anchor='middle'>"
                 "$ per call, standard calls →</text>")
    parts.append(f"<text transform='translate(20 {top + ph / 2:.1f}) rotate(-90)' fill='{ink}' font-size='21' "
                 "text-anchor='middle'>$ per call, after the rule change →</text>")
    for p in sorted(points, key=lambda p: p["x"]):
        colour, shape = styles.get(p.get("group", p["recipe"]), _OTHER_STYLE)
        tip = (f"{p['name']} (table {p['table']}) · {p['recipe']}{_seed(p)}: {_fmt(p['x'])} standard, "
               f"{_fmt(p['y'])} rule change{_carried(p)}")
        parts.append(f"<g><title>{escape(tip)}</title>{_marker(shape, sx(p['x']), sy(p['y']), 8, colour, panel)}</g>")
    parts.append("</svg>")
    return "".join(parts)


def _seed(p: dict[str, Any]) -> str:
    return f" seed {p['seed']}" if p.get("seed") is not None else ""


def _carried(p: dict[str, Any]) -> str:
    return f", requests carried out {p['carried']}" if p.get("carried") else ""


def _strip_svg(points: list[dict[str, Any]], order: list[str], styles: dict[str, tuple[str, str]],
               ranges: dict[str, tuple[float, float]] | None = None) -> str:
    """Inline SVG: one row per group, one dot per person (x = $ per call on the standard calls), a
    vertical bar at the group's mean, and a thin line from the lowest to the highest trained run."""
    rows = [g for g in order if any(p["group"] == g for p in points)]
    row_h, left, right, top, bottom = 38, 300, 16, 8, 54
    w, h = 800, top + bottom + row_h * len(rows)
    tx = _axis([p["x"] for p in points])
    x0, x1 = tx[0], tx[-1]
    pw = w - left - right

    def sx(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * pw

    ink, muted, line, panel = "#f2f5fa", "#9aa6bd", "#2b3650", "#1a2233"
    parts = [(f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Each person: dollars per call on the standard "
              "calls, grouped'>")]
    for v in tx:
        parts.append(f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{top}' y2='{top + row_h * len(rows)}' "
                     f"stroke='{line}'/>")
        parts.append(f"<text x='{sx(v):.1f}' y='{top + row_h * len(rows) + 24}' fill='{muted}' font-size='19' "
                     f"text-anchor='middle'>{v:g}</text>")
    parts.append(f"<text x='{left + pw / 2:.1f}' y='{h - 6}' fill='{ink}' font-size='20' text-anchor='middle'>"
                 "$ per call, standard calls →</text>")
    for i, g in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        colour, shape = styles.get(g, _OTHER_STYLE)
        mine = [p for p in points if p["group"] == g]
        parts.append(f"<text x='{left - 12}' y='{cy + 6:.1f}' fill='{ink}' font-size='18' text-anchor='end'>"
                     f"{escape(g)} <tspan fill='{muted}'>({len(mine)})</tspan></text>")
        mean = sum(p["x"] for p in mine) / len(mine)
        if ranges and g in ranges:
            lo_r, hi_r = ranges[g]
            parts.append(f"<line x1='{sx(lo_r):.1f}' x2='{sx(hi_r):.1f}' y1='{cy + row_h / 2 - 4:.1f}' "
                         f"y2='{cy + row_h / 2 - 4:.1f}' stroke='{colour}' stroke-width='2' opacity='0.7'>"
                         f"<title>{escape(g)}: trained runs from {_fmt(lo_r)} to {_fmt(hi_r)}</title></line>")
        parts.append(f"<line x1='{sx(mean):.1f}' x2='{sx(mean):.1f}' y1='{cy - row_h / 2 + 3:.1f}' "
                     f"y2='{cy + row_h / 2 - 3:.1f}' stroke='{colour}' stroke-width='4' stroke-linecap='round'>"
                     f"<title>{escape(g)}: mean {_fmt(mean)}</title></line>")
        for p in sorted(mine, key=lambda p: (p["x"], p["user"])):
            jitter = (int(hashlib.sha256(p["user"].encode()).hexdigest()[:4], 16) / 65535 - 0.5) * (row_h - 16)
            tip = f"{p['name']} (table {p['table']}) · {p['recipe']}{_seed(p)}: {_fmt(p['x'])}{_carried(p)}"
            parts.append(f"<g><title>{escape(tip)}</title>"
                         f"{_marker(shape, sx(p['x']), cy + jitter, 6, colour, panel)}</g>")
    parts.append("</svg>")
    return "".join(parts)


def _legend(order: list[str], styles: dict[str, tuple[str, str]], counts: dict[str, int], diagonal: bool = True) -> str:
    items = []
    shown_other = False
    for r in order:
        colour, shape = styles[r]
        if (colour, shape) == _OTHER_STYLE:
            if shown_other:
                continue
            others = [k for k in order if styles.get(k, _OTHER_STYLE) == _OTHER_STYLE]
            shown_other, label = True, ("custom" if others == ["custom"] else "other")
            n = sum(c for k, c in counts.items() if styles.get(k, _OTHER_STYLE) == _OTHER_STYLE)
        else:
            label, n = r, counts.get(r, 0)
        icon = f"<svg viewBox='0 0 20 20'>{_marker(shape, 10, 10, 7, colour, 'none')}</svg>"
        items.append(f"<span>{icon}{escape(label)} <span class='muted'>({n})</span></span>")
    if diagonal:
        items.append("<span><svg viewBox='0 0 20 20'><line x1='1' y1='19' x2='19' y2='1' stroke='#9aa6bd' "
                     "stroke-width='2' stroke-dasharray='4 3'/></svg><span class='muted'>same $ on both</span></span>")
    return f"<div class='legend'>{''.join(items)}</div>"


PREDICTED_PREFIXES = ("score-", "rule-")


def _predictions_html(predictions: list[dict[str, Any]]) -> str:
    blocks = []
    for q in predictions:
        if q["question"].startswith(PREDICTED_PREFIXES):
            continue  # shown in "predicted vs what happened"
        title = escape(q["question"].replace("-", " ").capitalize())
        stats = f"{q['count']} answer{'s' if q['count'] != 1 else ''}"
        if q.get("mean") is not None:
            stats += f" · mean {escape(_fmt(q['mean']))}"
        counts = list(q["counts"].items())
        top = max((c for _, c in counts), default=1)
        bars = "".join(
            f"<div class='bar'><span class='lab'>{escape(label)}</span>"
            f"<span><div class='fill' style='width:{100 * c / top:.0f}%'></div></span>"
            f"<span class='num'>{c}</span></div>"
            for label, c in counts[:5]
        )
        more = f"<div class='muted'>+{len(counts) - 5} other answers</div>" if len(counts) > 5 else ""
        empty = "" if counts else "<div class='muted'>No answers yet.</div>"
        blocks.append(f"<div class='q'><h3>{title} <span class='muted'>· {stats}</span></h3>{bars}{more}{empty}</div>")
    return "".join(blocks)


def _versus_html(rows: list[dict[str, Any]]) -> str:
    """The room's predictions per design and size next to what those people got."""
    if not rows:
        return ""

    def cells(d: dict[str, Any]) -> str:
        if not d["predicted"]:
            return "<td class='num'></td><td class='num'></td><td class='num muted'>-</td>"
        return (f"<td class='num'>{_fmt(d['mean_predicted'])}</td><td class='num'>{_fmt(d['mean_actual'])}</td>"
                f"<td class='num muted'>{d['people']}/{d['predicted']}</td>")

    body = "".join(f"<tr><td class='grp'>{escape(r['recipe'])}</td>{cells(r['score'])}{cells(r['rule'])}</tr>"
                   for r in rows)
    return ("<section class='card pv'><h2>The room predicted vs what happened ($ per call)</h2><table><thead>"
            "<tr><th></th><th class='num' colspan='3'>Standard calls</th><th class='num' colspan='3'>After the rule "
            "change</th></tr><tr><th>Design</th><th class='num'>Predicted</th><th class='num'>Got</th>"
            "<th class='num'>People</th><th class='num'>Predicted</th><th class='num'>Got</th>"
            f"<th class='num'>People</th></tr></thead><tbody>{body}</tbody></table>"
            "<div class='muted'>Means over the people who predicted and have a result (people with a result / "
            "people who predicted).</div></section>")


# Fixes are coloured by where their data came from; a fix that carries out fewer than half of the live
# model's requests gets a red ring (the "does nothing" trap).
_FIX_STYLES = {"generated": ("#3987e5", "circle"), "mixed": ("#199e70", "triangle"),
               "relabeled": ("#d55181", "diamond"), "ordinary": ("#c98500", "square"), "custom": _OTHER_STYLE}
_FIX_WORDS = {"generated": "generated calls", "mixed": "mixed", "relabeled": "relabeled logs",
              "ordinary": "ordinary calls only", "custom": "custom data"}
_TRAP = "#ff6b6b"


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _fix_scatter_svg(points: list[dict[str, Any]]) -> str:
    """Inline SVG: one point per fix; across, its change on its own failure's calls; up, its change on
    ordinary calls (both $ per call, fix minus live model); zero lines dashed."""
    w, h = 800, 380
    left, right, top, bottom = 96, 16, 14, 60
    tx, ty = _axis([p["x"] for p in points] + [0.0]), _axis([p["y"] for p in points] + [0.0])
    x0, x1, y0, y1 = tx[0], tx[-1], ty[0], ty[-1]
    pw, ph = w - left - right, h - top - bottom

    def sx(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * pw

    def sy(v: float) -> float:
        return top + ph - (v - y0) / (y1 - y0) * ph

    ink, muted, line, panel = "#f2f5fa", "#9aa6bd", "#2b3650", "#1a2233"
    parts = [("<svg viewBox='0 0 800 380' role='img' aria-label='Each fix: change on its own failure calls "
              "against change on ordinary calls'>")]
    for v in tx:
        parts.append(f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{top}' y2='{top + ph}' stroke='{line}'/>")
        parts.append(f"<text x='{sx(v):.1f}' y='{top + ph + 26}' fill='{muted}' font-size='20' "
                     f"text-anchor='middle'>{v:g}</text>")
    for v in ty:
        parts.append(f"<line x1='{left}' x2='{left + pw}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='{line}'/>")
        parts.append(f"<text x='{left - 10}' y='{sy(v) + 7:.1f}' fill='{muted}' font-size='20' "
                     f"text-anchor='end'>{v:g}</text>")
    parts.append(f"<line x1='{sx(0):.1f}' x2='{sx(0):.1f}' y1='{top}' y2='{top + ph}' stroke='{muted}' "
                 "stroke-width='1.5' stroke-dasharray='6 6'/>")
    parts.append(f"<line x1='{left}' x2='{left + pw}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' stroke='{muted}' "
                 "stroke-width='1.5' stroke-dasharray='6 6'/>")
    parts.append(f"<text x='{left + pw / 2:.1f}' y='{h - 8}' fill='{ink}' font-size='21' text-anchor='middle'>"
                 "$ per call on its own failure's calls, fix minus live model →</text>")
    parts.append(f"<text transform='translate(20 {top + ph / 2:.1f}) rotate(-90)' fill='{ink}' font-size='21' "
                 "text-anchor='middle'>$ per call on ordinary calls →</text>")
    for p in sorted(points, key=lambda p: (p["x"], p["user"])):
        colour, shape = _FIX_STYLES.get(p["group"], _OTHER_STYLE)
        carried = ("" if p.get("carried_out") is None else
                   f"; requests carried out {int(p['carried_out'])} of {int(p['calls'] or 0)}"
                   + ("" if p.get("live_carried_out") is None else f" (live model {int(p['live_carried_out'])})"))
        tip = (f"{p['name']} (table {p['table']}) · {p['failure']} · {p['sources']}: {_fmt(p['x'])} on its own calls, "
               f"{_fmt(p['y'])} on ordinary calls{carried}" + (" · FEWER THAN HALF CARRIED OUT" if p["trap"] else ""))
        jitter = (int(hashlib.sha256(f"{p['user']}{p['created_at']}".encode()).hexdigest()[:4], 16) / 65535 - 0.5) * 6
        cx, cy = sx(p["x"]) + jitter, sy(p["y"])
        ring = (f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='15' fill='none' stroke='{_TRAP}' stroke-width='3'/>"
                if p["trap"] else "")
        parts.append(f"<g><title>{escape(tip)}</title>{ring}{_marker(shape, cx, cy, 8, colour, panel)}</g>")
    parts.append("</svg>")
    return "".join(parts)


def _fixes_html(fixes: dict[str, Any] | None) -> str:
    """The Fixes card: per failure type, then every fix as a point."""
    rows = (fixes or {}).get("rows") or []
    points = (fixes or {}).get("points") or []
    if not rows:
        return ("<section class='card'><h2>Fixes</h2><div class='empty'>No fixes yet. Notebook 02 posts them with "
                "<code>fixes.post(...)</code>.</div></section>")

    def carried(r: dict[str, Any]) -> str:
        live = ("" if r["median_live_carried_out"] is None else
                f"<span class='rng'>live model {_pct(r['median_live_carried_out'])}</span>")
        return f"{_pct(r['median_carried_out'])}{live}"

    body = "".join(
        f"<tr><td class='grp'>{escape(r['failure'])}</td><td class='num'>{r['people']}</td>"
        f"<td class='num'>{r['fixed']} of {r['fixes']}</td><td class='num'>{_fmt(r['median_ordinary_change'])}</td>"
        f"<td class='num'>{carried(r)}</td>"
        f"<td class='num{' trap' if r['traps'] else ''}'>{r['traps']}</td></tr>"
        for r in rows)
    table = ("<table class='fx'><thead><tr><th>Failure type</th><th class='num'>People</th>"
             "<th class='num'>Fixed its calls</th><th class='num'>Median change on ordinary calls ($)</th>"
             "<th class='num'>Median requests carried out</th><th class='num'>Below half the live model's</th>"
             f"</tr></thead><tbody>{body}</tbody></table>")
    groups = (fixes or {}).get("groups") or []
    counts = {g: sum(1 for p in points if p["group"] == g) for g in groups}
    legend = "".join(
        f"<span><svg viewBox='0 0 20 20'>{_marker(_FIX_STYLES[g][1], 10, 10, 7, _FIX_STYLES[g][0], 'none')}</svg>"
        f"{escape(_FIX_WORDS[g])} <span class='muted'>({counts[g]})</span></span>" for g in groups)
    legend += (f"<span><svg viewBox='0 0 20 20'><circle cx='10' cy='10' r='8' fill='none' stroke='{_TRAP}' "
               "stroke-width='2.5'/></svg><span class='muted'>carries out fewer than half the live model's "
               "requests</span></span>")
    return ("<section class='card plot'><h2>Fixes: did it fix its calls, and what did it do to ordinary calls?</h2>"
            f"{table}{_fix_scatter_svg(points)}<div class='legend'>{legend}</div>"
            "<div class='muted'>One point per fix (people go around more than once; a repost of the same fix counts "
            "once). Changes are paired with the live model on the same calls. Fixed its calls: clearly fewer of its "
            "failure's own mistakes than the live model on the same calls (90% interval).</div></section>")


def _range(d: dict[str, Any] | None, money: bool = True) -> str:
    """The mean over seeds, with the lowest to highest seed on a small line below (when they differ)."""
    if not d:
        return "-"
    mean = _fmt(d["mean"]) if money else f"{d['mean']:.0f}"
    if d["lo"] == d["hi"]:
        return mean
    lo, hi = (f"{d['lo']:.1f}", f"{d['hi']:.1f}") if money else (f"{d['lo']:.0f}", f"{d['hi']:.0f}")
    return f"{mean}<span class='rng'>{lo} to {hi}</span>"


def _design_space_html(space: dict[str, Any] | None, predictions: list[dict[str, Any]] | None) -> str:
    """Every design trained before the event: dollars per call and requests carried out on both test sets,
    the mean over its training seeds with the range, and how many people predicted it works best."""
    designs = (space or {}).get("designs") or []
    if not designs:
        return ""
    votes = next((q.get("counts") or {} for q in predictions or [] if q.get("question") == "best-design"), {})

    def cells(d: dict[str, Any]) -> str:
        out = ""
        for name in ("standard", "rule_change"):
            s = d.get(name) or {}
            out += (f"<td class='num'>{_range(s.get('dollars'))}</td>"
                    f"<td class='num'>{_range(s.get('carried_out'), money=False)}</td>")
        return out

    calls = max(((d.get("standard") or {}).get("calls") or 0 for d in designs), default=0)
    rows = "".join(
        f"<tr><td class='grp'>{escape(str(d.get('words') or d.get('design')))} <span class='muted'>"
        f"({len(d.get('seeds') or [])} seed{'s' if len(d.get('seeds') or []) != 1 else ''})</span></td>{cells(d)}"
        f"<td class='num'>{votes.get(str(d.get('words')), 0)}</td></tr>" for d in designs)
    names = {"shared/live": "the live model (copy every call, seed 0)", "claude": "Claude", "base": "base model",
             "approve-everything": "approve everything"}
    refs = "".join(
        f"<tr><td class='grp'>{escape(names.get(str(r.get('model')), str(r.get('model'))))}</td>{cells(r)}"
        "<td class='num'></td></tr>" for r in (space or {}).get("references") or [])
    return ("<section class='card pv ds'><h2>Design space (trained before the event)</h2><table><thead>"
            "<tr><th></th><th class='num' colspan='2'>Standard calls</th><th class='num' colspan='2'>After the rule "
            "change</th><th></th></tr><tr><th>How the logs became training data</th><th class='num'>$ per call</th>"
            f"<th class='num'>Carried out (of {calls})</th><th class='num'>$ per call</th><th class='num'>Carried out"
            "</th><th class='num'>Voted best</th></tr></thead>"
            f"<tbody>{rows}{refs}</tbody></table><div class='muted'>Mean over the training seeds, with the lowest "
            "and highest seed below it. Carried out: calls where the agent changed an account, right or wrong."
            "</div></section>")


def _switch(by: str, with_size: bool = True) -> str:
    keys = [k for k in BY_LABELS if with_size or k != "size" or k == by]
    links = "".join(f"<a href='?by={k}' class='{'on' if k == by else ''}'>{escape(BY_LABELS[k])}</a>" for k in keys)
    return f"<nav class='switch'><span class='muted'>Colour by</span>{links}</nav>"


def leaderboard_html(summary: dict[str, Any], predictions: list[dict[str, Any]] | None = None,
                     versus: list[dict[str, Any]] | None = None, fixes: dict[str, Any] | None = None,
                     design_space: dict[str, Any] | None = None) -> str:
    """The projector page (the room view), grouped and coloured by ``summary["by"]`` (design, keep,
    labels, rules or size; switch with ``?by=``): the fixes (per failure type, and every fix as a point:
    change on its own calls against change on ordinary calls), every person's best standard score per
    group (one row per group), the scatter of standard against after-the-rule-change scores, the
    design space trained before the event, the room mean per group, the room's predictions next to
    what happened, every other prediction question, and per table the best member's score. Requests
    carried out stand next to dollars wherever dollars do."""
    metric = summary.get("metric")
    metric_label = escape(metric.replace("_", " ")) if metric else "score"
    by = summary.get("by") or "design"
    order = list(summary.get("group_order") or [])
    styles = _recipe_styles(order)
    strip = summary.get("strip") or []
    points = summary.get("points") or []
    counts: dict[str, int] = {}
    for p in strip:
        counts[p["group"]] = counts.get(p["group"], 0) + 1

    if strip:
        ranges = {r["group"]: r["run_range"] for r in summary.get("groups") or [] if r.get("run_range")}
        first = _strip_svg(strip, order, styles, ranges) + (
            "<div class='muted'>One dot per person per group (their best); the bar is the group's mean; the thin "
            "line spans the trained runs in the group (seeds and designs), lowest to highest.</div>")
    else:
        first = ("<div class='empty'>No results yet. Notebook 02 posts fixes (<code>fixes.post(...)</code>); "
                 "the design notebook posts designs (<code>nb.submit(...)</code>).</div>")
    first_card = (f"<section class='card plot'><h2>Standard calls: each person's best, by {escape(BY_LABELS[by])}</h2>"
                  f"{first}</section>")
    if points:
        pcounts: dict[str, int] = {}
        for p in points:
            pcounts[p["group"]] = pcounts.get(p["group"], 0) + 1
        second = _scatter_svg(points, styles) + _legend([g for g in order if g in pcounts], styles, pcounts)
    elif strip:
        second = ("<div class='empty'>Fills in as people post both scores (standard and after the rule change, "
                  "notebook 03).</div>")
    else:
        second = ""
    missing = len(strip) - len(points)
    note = (f"<div class='muted'>{missing} result{'s' if missing != 1 else ''} without a rule-change score "
            f"{'are' if missing != 1 else 'is'} not plotted.</div>" if points and missing > 0 else "")
    second_card = (f"<section class='card plot'><h2>Before and after the rule change</h2>{second}{note}</section>"
                   if second else "")
    main = f"<div class='main'>{_fixes_html(fixes)}{first_card}{second_card}</div>"

    group_rows = "".join(
        "<tr><td class='recipe'>{icon}{name}</td><td class='num'>{mean}</td><td class='num'>{carried}</td>"
        "<td class='num'>{rule}</td><td class='num'>{n}</td></tr>"
        .format(
            icon=(f"<svg viewBox='0 0 20 20' style='width:.8em;height:.8em;margin-right:.3em'>"
                  f"{_marker(styles[r['group']][1], 10, 10, 7, styles[r['group']][0], 'none')}</svg>"
                  if r["group"] in styles else ""),
            name=escape(r["group"]), mean=_fmt(r["mean"]), carried=_pct(r.get("mean_carried_out")),
            rule=_fmt(r.get("mean_rule_change")), n=r["count"])
        for r in summary.get("groups") or []
    )
    groups = (
        f"<section class='card'><h2>By {escape(BY_LABELS[by])} (room mean, $ per call)</h2><table><thead><tr>"
        "<th></th><th class='num'>Standard</th><th class='num'>Carried out</th><th class='num'>Rule change</th>"
        f"<th class='num'>People</th></tr></thead><tbody>{group_rows}</tbody></table></section>"
        if group_rows else ""
    )
    others = _predictions_html(predictions or [])
    preds = f"<section class='card'><h2>The room predicted</h2>{others}</section>" if others else ""
    space = _design_space_html(design_space, predictions)
    side = f"<div class='side'>{space}{groups}{_versus_html(versus or [])}{preds}</div>"

    ranked = sorted(summary["tables"], key=lambda t: (-t.get("score", t["best"][0]["metrics"].get(metric, 0)),
                                                       t["table"]))

    def carried(e: dict[str, Any]) -> str:
        m = e["metrics"]
        if m.get("carried_out") is None or not m.get("calls"):
            return ""
        return (f" <span class='what' title='requests carried out'>{int(m['carried_out'])}/{int(m['calls'])}"
                "</span>")

    table_rows = "".join(
        "<div class='trow'><span><span class='who'>Table {table}</span> <span class='what'>{name} · {recipe}"
        "</span></span><span class='score'>{score}{carried}</span></div>".format(
            table=t["table"], name=escape(t["best"][0]["name"]), recipe=escape(t["best"][0]["recipe"]),
            carried=carried(t["best"][0]), score=_fmt(t["best"][0]["metrics"].get(metric)))
        for t in ranked
    )
    tables = (f"<section class='card' style='margin-top:1em'><h2>Tables (score = best member's {metric_label})</h2>"
              f"<div class='tables'>{table_rows}</div></section>" if table_rows else "")
    body = (
        f"<header><h1>Room view</h1>{_switch(by, len(summary.get('sizes') or []) > 1)}<span class='muted'>{summary.get('people', 0)} people · "
        f"{summary['entries']} submissions · refreshes every 5 s</span></header>"
        f"<div class='layout'>{main}{side}</div>{tables}"
    )
    return _page("Room view", _LEADERBOARD_CSS, body, refresh_url=f"?by={by}")


def _table(headers: list[str], rows: list[list[str]], empty: str) -> str:
    if not rows:
        return f"<p class='muted'>{escape(empty)}</p>"
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def admin_html(state: dict[str, Any]) -> str:
    """The organiser dashboard: workers, queue, running jobs, users, Claude usage, recent errors."""
    workers = state["workers"]
    healthy = sum(1 for w in workers if w["healthy"])
    claude = state["claude"]
    totals = claude.get("totals", {})
    tiles = [
        ("GPU workers", f"<span class='{'ok' if healthy else 'bad'}'>{healthy}</span> / {len(workers)}"),
        ("Queued", str(state["queue_length"])),
        ("Running", str(state["running_jobs"])),
        ("Users", str(state["users"]["count"])),
        ("Claude requests", f"{totals.get('requests', 0):,}"),
        ("Claude cache hits", f"{totals.get('cache_hits', 0):,}"),
        ("Claude in flight", str(claude.get("in_flight", 0))),
    ]
    loop, db = state.get("loop") or {}, state.get("db") or {}
    if loop.get("lag_ms_p95") is not None:  # above about 100 ms the API (one process) is at its limit
        lag = loop["lag_ms_p95"]
        tiles.append(("Event-loop lag p95", f"<span class='{'bad' if lag > 100 else 'ok'}'>{lag:.0f} ms</span>"))
    if db:
        tiles.append(("Database max", f"{db.get('max_ms', 0):.0f} ms"))
    tiles_html = "".join(f"<div class='tile'><span class='muted'>{escape(k)}</span><b>{v}</b></div>" for k, v in tiles)

    worker_rows = [
        [
            escape(w["id"]),
            escape(w["gpu"]),
            "<span class='ok'>yes</span>" if w["healthy"] else "<span class='bad'>no</span>",
            escape(w["state"]),
            str(w["inflight"]),
            f"{w.get('last_seen_s', 0):.0f}s ago",
            escape(w.get("job_id") or ""),
            escape(", ".join(w["loaded_adapters"])[:300]),
        ]
        for w in workers
    ]
    job_rows = [
        [
            escape(j["id"]),
            escape(j["owner"]),
            escape(j["name"]),
            escape(j["status"]),
            str(j["position"] or ""),
            escape(j["worker"] or ""),
            escape(f"{j['progress'].get('step') or 0}/{j['progress'].get('total_steps') or '?'}"),
            escape(j["started_at"] or j["created_at"]),
        ]
        for j in state["jobs"]["active"]
    ]
    usage_rows = [
        [escape(u["user"]), f"{u['requests']:,}", f"{u['cache_hits']:,}", f"{u['input_tokens']:,}",
         f"{u['output_tokens']:,}", f"{u['errors']:,}"]
        for u in claude.get("by_user", [])[:30]
    ]
    error_rows = [
        [escape(e["at"]), escape(e["where"]), escape(e.get("user") or ""), f"<code>{escape(e['message'])}</code>"]
        for e in state["recent_errors"][:30]
    ]
    counts = state["jobs"]["counts"]
    body = (
        "<h1>Workshop admin</h1>"
        f"<div class='muted'>base model {escape(state['base_model'])} · Claude backend "
        f"{escape(claude.get('backend', ''))} (thinking {escape(claude.get('thinking', ''))}) · refreshes every 5 s</div>"
        f"<div class='tiles'>{tiles_html}</div>"
        "<h2>Workers</h2>"
        + _table(["id", "gpu", "healthy", "state", "in flight", "last heartbeat", "job", "loaded adapters"],
                 worker_rows, "No workers registered.")
        + "<h2>Queue and running jobs</h2>"
        + _table(["job", "owner", "name", "status", "position", "worker", "step", "since"], job_rows,
                 "Nothing queued or running.")
        + "<p class='muted'>All jobs: "
        + " · ".join(f"{escape(k)} {v}" for k, v in counts.items())
        + "</p><h2>Claude usage (top 30 users)</h2>"
        + _table(["user", "requests", "cache hits", "input tokens", "output tokens", "errors"], usage_rows,
                 "No Claude requests yet.")
        + "<h2>Recent errors</h2>"
        + _table(["at", "where", "user", "message"], error_rows, "No errors.")
    )
    return _page("Workshop admin", _ADMIN_CSS, body)


_LOGIN_CSS = """
body { display:flex; min-height:100vh; align-items:center; justify-content:center; font-size:16px; }
form { background:var(--panel); padding:24px 28px; border-radius:8px; display:flex; flex-direction:column;
       gap:12px; min-width:300px; }
input, button { font-size:16px; padding:8px 10px; border-radius:4px; border:1px solid var(--line); }
input { background:var(--bg); color:var(--ink); }
button { background:var(--accent); color:#111; font-weight:700; cursor:pointer; border:none; }
"""


def admin_login_html(error: str = "", action: str = "admin/login") -> str:
    """A login form for the admin page: posts the token once, then a cookie keeps the session.

    `action` is relative so the form works both at / and under /services/workshop/.
    """
    note = f"<div class='bad'>{escape(error)}</div>" if error else ""
    body = (
        f"<form method='post' action='{escape(action)}'><h1>Workshop admin</h1>"
        "<label class='muted' for='token'>Admin token</label>"
        "<input id='token' name='token' type='password' autocomplete='current-password' autofocus required>"
        f"{note}<button type='submit'>Sign in</button></form>"
    )
    return _page("Workshop admin", _ADMIN_CSS + _LOGIN_CSS, body, refresh_s=None)
