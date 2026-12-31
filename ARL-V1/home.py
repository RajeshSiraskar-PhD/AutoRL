"""Landing page graphics: the problem, the AutoRL pipeline and the learning loop, as themed SVG."""
from html import escape

# Tool wear in IEEE_01.csv, sampled every 20 steps. Kept here so the page needs no data file.
WEAR_STEP = 20.02
WEAR = [198.9, 210.0, 226.1, 234.2, 237.3, 237.4, 237.4, 237.4, 239.8, 242.2, 243.6, 244.3, 244.6, 244.6, 244.6,
        244.6, 244.8, 245.4, 245.6, 245.9, 246.1, 247.6, 248.9, 250.0, 250.9, 253.3, 256.5, 259.4, 262.3, 265.2,
        268.4, 271.0, 273.4, 275.6, 277.6, 279.6, 281.0, 282.3, 283.4, 284.4, 285.6, 289.5, 293.9, 297.7, 301.4,
        304.9, 308.3, 311.5, 314.5, 317.9, 320.1, 322.7]
THRESHOLD, WINDOW_WEAR = 300, 270  # the reward bonus starts at 90% of the threshold
WINDOW_STEPS = (805, 900)          # where this tool passes 270 and 300 (earlier values: 614, 874)


def _svg(width, height, label, body, min_width):
    # Shown with st.markdown, because st.html strips SVG. Markdown needs it on one line.
    body = " ".join(body.split())
    return (f'<div style="overflow-x:auto"><svg viewBox="-2 -2 {width + 4} {height + 4}" role="img" aria-label="{escape(label)}" '
            f'style="width:100%;min-width:{min_width}px;display:block;font-family:inherit">{body}</svg></div>')


def _text(x, y, text, color, size=15, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(text)}</text>')


def _lines(x, y, lines, color, size=14, gap=20, anchor="start"):
    return "".join(_text(x, y + i * gap, line, color, size, anchor=anchor) for i, line in enumerate(lines))


def intro(t):
    return f"""
    <div style="max-width:62rem">
      <h1 style="font-size:clamp(3.5rem,9vw,6.5rem);line-height:.95;letter-spacing:-.035em;font-weight:700;
                 color:{t['accent_text']};margin:0;padding:0">AutoRL</h1>
      <p style="font-size:clamp(1.3rem,2.4vw,1.9rem);line-height:1.3;color:{t['ink']};margin:1.1rem 0 0;max-width:46rem">
        Reinforcement learning agents that decide when to replace a cutting tool, from sensor signals alone.</p>
      <p style="font-size:1.05rem;color:{t['muted']};margin:.7rem 0 0">Rajesh Siraskar | Symbiosis Institute of Technology, Pune | R.V.1.0 | Dec-20026</p>
    </div>"""


def wear_figure(t):
    """The problem in one picture: replace too early, in the window, or too late."""
    left, right, top, bottom = 0, 1120, 34, 270
    last = (len(WEAR) - 1) * WEAR_STEP
    x = lambda step: left + (right - left) * step / last  # noqa: E731
    y = lambda wear: bottom - (bottom - top) * (wear - 190) / (330 - 190)  # noqa: E731
    points = [(x(i * WEAR_STEP), y(w)) for i, w in enumerate(WEAR)]
    path = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in points)
    start, end = (x(s) for s in WINDOW_STEPS)
    wear = t["series"][1]
    body = f"""
    <rect x="{left}" y="{top}" width="{start - left:.1f}" height="{bottom - top}" fill="{t['off']}" opacity=".45"/>
    <rect x="{start:.1f}" y="{top}" width="{end - start:.1f}" height="{bottom - top}" fill="{t['good']}" opacity=".2"/>
    <rect x="{end:.1f}" y="{top}" width="{right - end:.1f}" height="{bottom - top}" fill="{t['critical']}" opacity=".2"/>
    <line x1="{left}" x2="{right}" y1="{y(THRESHOLD):.1f}" y2="{y(THRESHOLD):.1f}" stroke="{t['critical']}"
          stroke-width="1.5" stroke-dasharray="3 5"/>
    <path class="wear-line" d="{path}" pathLength="1" fill="none" stroke="{wear}" stroke-width="4"
          stroke-linejoin="round" stroke-linecap="round"/>
    """
    body += _text(14, y(THRESHOLD) - 9, "Wear threshold", t["ink"], 14)
    body += _text(130, 208, "Tool wear", t["ink"], 15, 600)
    body += _text(start / 2, 22, "Too early wastes tool life", t["ink"], 16, 600, "middle")
    body += _text((start + end) / 2, 22, "Replace here", t["ink"], 16, 600, "middle")
    body += _text((end + right) / 2, 22, "Too late", t["ink"], 16, 600, "middle")
    body += _text(right, 292, "Machining time. Measured wear of one milling tool (IEEE_01).", t["muted"], 13, anchor="end")
    return _svg(1120, 300, "Tool wear rises over time towards a threshold. Replacing early wastes tool life, "
                "replacing after the threshold is too late, and there is a window in between.", body, 760)


def _box(x, y, w, h, t, fill=None, stroke=None, width=1.2):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill or t["hover"]}" '
            f'stroke="{stroke or t["border"]}" stroke-width="{width}"/>')


def _link(x1, y1, x2, y2, color, arrow=True):
    mid = (x1 + x2) / 2
    stop = x2 - 7 if arrow else x2
    line = (f'<path d="M{x1},{y1} C{mid},{y1} {mid},{y2} {stop},{y2}" fill="none" stroke="{color}" '
            f'stroke-width="1.8"/>')
    head = f'<path d="M{x2 - 9},{y2 - 5} L{x2},{y2} L{x2 - 9},{y2 + 5} Z" fill="{color}"/>' if arrow else ""
    return line + head


def pipeline_figure(t, algorithms, attention):
    """Flow chart of the AutoRL pipeline, in the order the app runs it."""
    cols = [(0, 210), (242, 170), (476, 178), (718, 176), (958, 162)]
    heads = ["Load sensor data", "Train base agents", "Keep the best", "Add attention", "Compare and test"]
    centre, box_h, gap = 174, 50, 14
    ink, muted, line, accent = t["ink"], t["muted"], t["series"][0], t["primary"]
    body = ""
    for i, ((x, w), head) in enumerate(zip(cols, heads), 1):
        body += _text(x, 24, f"{i}. {head}", ink, 17, 650)

    def stack(items, x, w):
        total = len(items) * box_h + (len(items) - 1) * gap
        ys = [centre - total / 2 + k * (box_h + gap) for k in range(len(items))]
        out = "".join(_box(x, y0, w, box_h, t) + _text(x + w / 2, y0 + 31, name, ink, 16, 600, "middle")
                      for name, y0 in zip(items, ys))
        return out, [y0 + box_h / 2 for y0 in ys]

    # Links first, so boxes sit on top of them.
    base, base_y = stack(algorithms, *cols[1])
    att, att_y = stack(attention, *cols[3])
    for y0 in base_y:
        body += _link(cols[0][0] + cols[0][1], centre, cols[1][0], y0, line)
        body += _link(cols[1][0] + cols[1][1], y0, cols[2][0], centre, line)
    for y0 in att_y:
        body += _link(cols[2][0] + cols[2][1], centre, cols[3][0], y0, line)
        body += _link(cols[3][0] + cols[3][1], y0, cols[4][0], centre, line)
    body += base + att

    x, w = cols[0]
    body += _box(x, centre - 90, w, 180, t)
    divider = x + w / 2
    body += (f'<line x1="{divider:.1f}" x2="{divider:.1f}" y1="{centre - 76}" y2="{centre + 76}" '
             f'stroke="{t["border"]}" stroke-width="1" opacity=".75"/>')
    body += _text(x + 12, centre - 64, "IEEE", ink, 12, 600)
    body += _text(x + 12, centre - 48, "7 parameters", muted, 11)
    body += _lines(x + 12, centre - 21, ["Force (X, Y, Z)", "Vibration (X, Y, Z)", "Acoustic RMS"],
                   muted, 11, 18)
    body += _text(divider + 10, centre - 64, "SIT", ink, 12, 600)
    body += _text(divider + 10, centre - 48, "8 parameters", muted, 11)
    body += _lines(divider + 10, centre - 21, ["Spindle vibration", "Table vibration", "Spindle sound",
                                                "Table sound", "Load (X, Y, Z)", "Current"], muted, 11, 18)
    x, w = cols[2]
    body += _box(x, centre - 80, w, 160, t, fill=accent, stroke=accent)
    body += _text(x + 16, centre - 48, "Best base agent", "#FFFFFF", 16, 600)
    body += _lines(x + 16, centre - 20, ["Score from 0 to 1:", "50% timing", "25% replaced before", "the limit", "25% late reward"], "#FFFFFF", 14, 19)
    x, w = cols[4]
    body += _box(x, centre - 80, w, 160, t, fill=t["tint"], stroke=line, width=2)
    body += _text(x + 14, centre - 48, "Chosen agent", ink, 16, 600)
    body += _lines(x + 14, centre - 20, ["Tested on a tool it", "has not seen:", "when does it say", "replace?"], ink, 14, 21)

    notes = [(cols[1], ["One agent for each learning", "rate and discount factor"]),
             (cols[3], ["Four ways to focus on the", "signals that matter"])]
    for (x, w), lines in notes:
        body += _lines(x + w / 2, 326, lines, muted, 14, 19, "middle")
    return _svg(1120, 362, "AutoRL pipeline: compare IEEE data with 7 sensor inputs and SIT data with 8, "
                "then train base agents, keep the best, add attention mechanisms, and compare and test "
                "the chosen agent.", body, 900)


def loop_figure(t):
    """State, action, reward."""
    ink, muted, line = t["ink"], t["muted"], t["series"][0]
    body = _box(0, 84, 164, 92, t, fill=t["primary"], stroke=t["primary"])
    body += _text(82, 125, "Agent", "#FFFFFF", 18, 650, "middle") + _text(82, 149, "neural network", "#FFFFFF", 14, anchor="middle")
    body += _box(376, 84, 164, 92, t)
    body += _text(458, 125, "Machine", ink, 18, 650, "middle") + _text(458, 149, "recorded tool run", muted, 14, anchor="middle")
    body += f'<path d="M82,84 V40 H458 V76" fill="none" stroke="{line}" stroke-width="2"/>'
    body += f'<path d="M453,75 L458,84 L463,75 Z" fill="{line}"/>'
    body += f'<path d="M458,176 V220 H82 V184" fill="none" stroke="{line}" stroke-width="2"/>'
    body += f'<path d="M77,185 L82,176 L87,185 Z" fill="{line}"/>'
    body += _text(270, 28, "Action: continue or replace", ink, 16, 600, "middle")
    body += _text(270, 244, "State: sensor readings, and a reward", ink, 16, 600, "middle")
    body += _lines(270, 124, ["Tool wear itself is", "hidden from the agent"], muted, 14, 20, "middle")
    return _svg(540, 256, "The agent sees sensor readings, chooses to continue or replace, and gets a reward.", body, 420)


def reward_table(t, r1, r2, r3, r4):
    """The reward rules, computed from the constants in rl_pdm so the page cannot drift from the code."""
    rows = [
        ("Keep running below the threshold", r1, "each step"),
        ("Replace above 90% of the threshold", r3 + r4, "ideal"),
        ("Replace between 80% and 90%", r3 + 0.6 * r4, ""),
        ("Replace between 70% and 80%", r3 + 0.3 * r4, ""),
        ("Replace earlier than that", r3, ""),
        ("Replace after the threshold", r2 * 0.5, ""),
        ("Keep running past the threshold", r2, "ends the run"),
    ]
    cells = ""
    for name, value, note in rows:
        color = t["good"] if value > 0 else t["critical"]
        if t["base"] == "dark" and value > 0:
            color = "#4CC95F"
        sign = "+" if value > 0 else "\u2212"
        note = f' <span style="color:{t["muted"]}">({note})</span>' if note else ""
        cells += (f'<tr><td style="padding:.42rem 0;border:0;border-bottom:1px solid {t["border"]};color:{t["ink"]}">'
                  f'{escape(name)}{note}</td><td style="padding:.42rem 0;border:0;border-bottom:1px solid {t["border"]};'
                  f'text-align:right;font-weight:650;color:{color};font-variant-numeric:tabular-nums">'
                  f'{sign}{abs(value):g}</td></tr>')
    return f'<table style="width:100%;border-collapse:collapse;font-size:1rem;margin:0">{cells}</table>'
