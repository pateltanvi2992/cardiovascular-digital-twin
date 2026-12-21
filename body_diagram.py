"""
Live full-body wireframe diagram for the dashboard.

Draws an original low-poly human figure (SVG) in a sci-fi style, connected
to the twin's current values:
  - the heart pulses at the twin's heart rate and glows in the risk colour
  - callout panels link body parts to BP, heart rate, risk, cholesterol,
    BMI and glucose, coloured by status (green / amber / pink)
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import Delaunay

GREEN, AMBER, PINK, CYAN = "#3dffa8", "#ffc14d", "#ff4f8b", "#3ee6ff"

# ------------------------------------------------------------ body shape
# body drawn in a 300 x 600 box. Shapes: ("e", cx, cy, rx, ry) ellipse,
# ("c", x1, y1, x2, y2, r) capsule (rounded segment)
_LEFT = [("c", 104, 122, 84, 222, 14), ("c", 84, 222, 70, 318, 10.5), ("e", 66, 338, 10, 15),
         ("c", 132, 285, 126, 402, 21), ("c", 126, 402, 124, 520, 13.5), ("e", 121, 540, 13, 8)]
_SHAPES = [("e", 150, 52, 27, 33), ("c", 150, 80, 150, 108, 12),
           ("c", 108, 122, 192, 122, 17), ("e", 150, 178, 50, 70),
           ("e", 150, 262, 46, 38)]
for s in _LEFT:  # mirror left side to the right
    if s[0] == "e":
        _SHAPES += [s, ("e", 300 - s[1], s[2], s[3], s[4])]
    else:
        _SHAPES += [s, ("c", 300 - s[1], s[2], 300 - s[3], s[4], s[5])]


def _inside(x, y, pad=0.0):
    for s in _SHAPES:
        if s[0] == "e":
            _, cx, cy, rx, ry = s
            if ((x - cx) / (rx + pad)) ** 2 + ((y - cy) / (ry + pad)) ** 2 <= 1:
                return True
        else:
            _, x1, y1, x2, y2, r = s
            dx, dy = x2 - x1, y2 - y1
            t = np.clip(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
            if (x - x1 - t * dx) ** 2 + (y - y1 - t * dy) ** 2 <= (r + pad) ** 2:
                return True
    return False


def _outline_points(step=11):
    pts = []
    for s in _SHAPES:
        if s[0] == "e":
            _, cx, cy, rx, ry = s
            n = max(8, int(2 * np.pi * max(rx, ry) / step))
            for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
                pts.append((cx + rx * np.cos(a), cy + ry * np.sin(a)))
        else:
            _, x1, y1, x2, y2, r = s
            L = np.hypot(x2 - x1, y2 - y1)
            nx, ny = -(y2 - y1) / L, (x2 - x1) / L
            for t in np.linspace(0, 1, max(2, int(L / step)) + 1):
                px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                pts += [(px + nx * r, py + ny * r), (px - nx * r, py - ny * r)]
    # keep only points on the outer silhouette
    return [p for p in pts if not _inside(p[0], p[1], pad=-2.5)]


@lru_cache(maxsize=1)
def _mesh():
    rng = np.random.default_rng(3)
    pts = _outline_points()
    for y in np.arange(18, 552, 11.5):
        for x in np.arange(40, 262, 11.5):
            jx, jy = x + rng.uniform(-4.5, 4.5), y + rng.uniform(-4.5, 4.5)
            if _inside(jx, jy, pad=-4):
                pts.append((jx, jy))
    pts = np.array(pts)
    tri = Delaunay(pts)
    edges = set()
    for a, b, c in tri.simplices:
        cx, cy = pts[[a, b, c]].mean(axis=0)
        if not _inside(cx, cy, pad=-1):
            continue
        for i, j in ((a, b), (b, c), (a, c)):
            if np.hypot(*(pts[i] - pts[j])) < 26:
                edges.add((min(i, j), max(i, j)))
    return pts, sorted(edges)


# ------------------------------------------------------------ status rules
def _status(kind, v, v2=None):
    """General adult reference ranges -> (label, colour)."""
    if v is None:
        return "no data", "#7f9cc7"
    if kind == "bp":
        if v >= 130 or (v2 or 0) >= 80:
            return "High", PINK
        if v >= 120:
            return "Elevated", AMBER
        return "Normal", GREEN
    if kind == "hr":
        return ("Normal", GREEN) if 60 <= v <= 100 else ("Check", AMBER)
    if kind == "chol":
        return ("Desirable", GREEN) if v < 200 else ("Borderline", AMBER) if v < 240 else ("High", PINK)
    if kind == "bmi":
        if v < 18.5:
            return "Under", AMBER
        return ("Healthy", GREEN) if v < 25 else ("Over", AMBER) if v < 30 else ("Obese", PINK)
    if kind == "glu":
        return ("Normal", GREEN) if v < 100 else ("Raised", AMBER) if v < 126 else ("High", PINK)
    if kind == "risk":
        return ("Low", GREEN) if v < .10 else ("Moderate", AMBER) if v < .20 else ("High", PINK)
    return "", CYAN


# ------------------------------------------------------------ render
def body_html(state: dict, risk: float, measured=None, title="DIGITAL TWIN · LIVE"):
    """state: twin values (sysBP, diaBP, heartRate, totChol, BMI, glucose).
    measured: set of keys measured on the real person (others marked 'est.')."""
    measured = set(measured) if measured is not None else set(state)
    pts, edges = _mesh()
    OX, OY = 300, 40                       # where the body sits in the 900 x 660 canvas

    def P(x, y):
        return x + OX, y + OY

    lines = "".join(
        f"<line x1='{pts[i][0]+OX:.1f}' y1='{pts[i][1]+OY:.1f}' "
        f"x2='{pts[j][0]+OX:.1f}' y2='{pts[j][1]+OY:.1f}'/>" for i, j in edges)
    dots = "".join(f"<circle cx='{x+OX:.1f}' cy='{y+OY:.1f}' r='1.5'/>" for x, y in pts)

    hr = float(state.get("heartRate") or 72)
    beat = 60.0 / max(35, min(hr, 180))
    r_label, r_col = _status("risk", risk)
    hx, hy = P(163, 160)                    # heart position (person's left chest)

    def est(k):
        return "" if k in measured else " <tspan class='est'>est.</tspan>"

    panels = [
        # (side, panel y, anchor on body, title, value text, unit, status)
        ("L", 70, P(162, 160), "HEART RATE", f"{hr:.0f}{est('heartRate')}", "bpm",
         _status("hr", hr)),
        ("L", 230, P(78, 255), "BLOOD PRESSURE",
         f"{state.get('sysBP', 0):.0f}/{state.get('diaBP', 0):.0f}{est('sysBP')}", "mmHg",
         _status("bp", state.get("sysBP"), state.get("diaBP"))),
        ("L", 390, P(150, 52), "STROKE HISTORY",
         "Yes" if state.get("prevalentStroke") else "No", "",
         ("Yes", AMBER) if state.get("prevalentStroke") else ("None", GREEN)),
        ("R", 70, P(150, 185), "10-YR HEART RISK", f"{risk*100:.1f}%", "", (r_label, r_col)),
        ("R", 200, P(132, 205), "CHOLESTEROL", f"{state.get('totChol', 0):.0f}{est('totChol')}",
         "mg/dL", _status("chol", state.get("totChol"))),
        ("R", 330, P(160, 255), "BMI", f"{state.get('BMI', 0):.1f}{est('BMI')}", "",
         _status("bmi", state.get("BMI"))),
        ("R", 460, P(140, 232), "GLUCOSE", f"{state.get('glucose', 0):.0f}{est('glucose')}",
         "mg/dL", _status("glu", state.get("glucose"))),
    ]
    panel_svg = ""
    for side, py, (ax, ay), name, val, unit, (lab, col) in panels:
        px = 20 if side == "L" else 690
        joint_x = px + 190 if side == "L" else px
        mid_x = joint_x + 30 if side == "L" else joint_x - 30
        panel_svg += f"""
        <polyline class='link' points='{joint_x},{py+38} {mid_x},{py+38} {ax},{ay}'
                  style='stroke:{col}'/>
        <circle cx='{ax}' cy='{ay}' r='4' fill='{col}' class='node'/>
        <circle cx='{ax}' cy='{ay}' r='4' fill='none' stroke='{col}' class='ping'/>
        <g transform='translate({px},{py})'>
          <rect width='190' height='76' rx='10' class='panel' style='stroke:{col}'/>
          <rect x='0' y='12' width='3' height='52' fill='{col}'/>
          <text x='14' y='22' class='ptitle'>{name}</text>
          <text x='14' y='52' class='pval'>{val} <tspan class='unit'>{unit}</tspan></text>
          <text x='14' y='68' class='plab' fill='{col}'>● {lab}</text>
        </g>"""

    ticks = "".join(
        f"<line x1='{450 + 150*np.cos(a):.1f}' y1='{618 + 26*np.sin(a):.1f}' "
        f"x2='{450 + 160*np.cos(a):.1f}' y2='{618 + 28*np.sin(a):.1f}'/>"
        for a in np.linspace(0, 2 * np.pi, 48, endpoint=False))

    return f"""
<div style="width:100%;display:flex;justify-content:center">
<svg viewBox="0 0 900 660" style="width:100%;max-width:1000px" xmlns="http://www.w3.org/2000/svg">
<style>
  .mesh line {{ stroke:{CYAN}; stroke-width:.6; opacity:.38 }}
  .mesh circle {{ fill:#dff9ff; opacity:.85 }}
  .panel {{ fill:rgba(15,45,110,.55); stroke-width:1.2 }}
  .ptitle {{ fill:#9fc7ff; font:600 10.5px sans-serif; letter-spacing:1.5px }}
  .pval {{ fill:#fff; font:700 22px sans-serif }}
  .unit {{ fill:#9fc7ff; font:400 11px sans-serif }}
  .est {{ fill:#7f9cc7; font:italic 400 10px sans-serif }}
  .plab {{ font:600 11px sans-serif }}
  .link {{ fill:none; stroke-width:1.1; opacity:.75; stroke-dasharray:4 3 }}
  .ping {{ animation: ping 2s infinite; transform-box:fill-box; transform-origin:center }}
  @keyframes ping {{ 0% {{ transform:scale(1); opacity:.9 }} 100% {{ transform:scale(3.2); opacity:0 }} }}
  .heart {{ animation: beat {beat:.3f}s infinite; transform-box:fill-box; transform-origin:center }}
  @keyframes beat {{ 0%,100% {{ transform:scale(1) }} 12% {{ transform:scale(1.28) }}
                     24% {{ transform:scale(1) }} 36% {{ transform:scale(1.15) }} 48% {{ transform:scale(1) }} }}
  .scan {{ animation: scan 4.5s linear infinite }}
  @keyframes scan {{ 0% {{ transform:translateY(0) }} 100% {{ transform:translateY(560px) }} }}
  .ring {{ fill:none; stroke:{CYAN} }}
  .spin1 {{ animation: dash 9s linear infinite }} .spin2 {{ animation: dash 14s linear infinite reverse }}
  @keyframes dash {{ to {{ stroke-dashoffset:-400 }} }}
  .ticks line {{ stroke:{CYAN}; stroke-width:1; opacity:.5 }}
  .hud {{ fill:#9fc7ff; font:600 11px monospace; letter-spacing:2px }}
</style>
<defs>
  <radialGradient id="glow"><stop offset="0" stop-color="{r_col}" stop-opacity=".9"/>
    <stop offset="1" stop-color="{r_col}" stop-opacity="0"/></radialGradient>
  <radialGradient id="aura"><stop offset="0" stop-color="#2f7bff" stop-opacity=".35"/>
    <stop offset="1" stop-color="#2f7bff" stop-opacity="0"/></radialGradient>
  <linearGradient id="scang" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{CYAN}" stop-opacity="0"/><stop offset=".5" stop-color="{CYAN}" stop-opacity=".45"/>
    <stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></linearGradient>
  <filter id="soft"><feGaussianBlur stdDeviation="1.2"/></filter>
  <clipPath id="bodyclip"><rect x="330" y="40" width="240" height="560"/></clipPath>
</defs>

<text x="450" y="22" text-anchor="middle" class="hud">{title}</text>
<ellipse cx="450" cy="330" rx="200" ry="300" fill="url(#aura)"/>

<!-- platform -->
<ellipse cx="450" cy="618" rx="185" ry="34" class="ring" stroke-width="1" opacity=".35"/>
<ellipse cx="450" cy="618" rx="140" ry="25" class="ring spin1" stroke-width="3" opacity=".7" stroke-dasharray="40 14"/>
<ellipse cx="450" cy="618" rx="100" ry="18" class="ring spin2" stroke-width="2" opacity=".6" stroke-dasharray="10 8"/>
<ellipse cx="450" cy="618" rx="55" ry="10" fill="{CYAN}" opacity=".25" filter="url(#soft)"/>
<g class="ticks">{ticks}</g>

<!-- wireframe body -->
<g class="mesh">{lines}{dots}</g>
<g clip-path="url(#bodyclip)"><rect class="scan" x="330" y="30" width="240" height="22" fill="url(#scang)"/></g>

<!-- heart -->
<circle cx="{hx}" cy="{hy}" r="34" fill="url(#glow)" class="heart"/>
<path class="heart" fill="{r_col}" opacity=".95"
  d="M{hx},{hy+11} C{hx-15},{hy} {hx-13},{hy-11} {hx-6},{hy-11} C{hx-2},{hy-11} {hx},{hy-8} {hx},{hy-6}
     C{hx},{hy-8} {hx+2},{hy-11} {hx+6},{hy-11} C{hx+13},{hy-11} {hx+15},{hy} {hx},{hy+11} Z"/>

{panel_svg}
</svg></div>"""
