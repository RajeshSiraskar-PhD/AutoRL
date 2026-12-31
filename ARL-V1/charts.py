"""Plotly figures for the AutoRL workbench. No Streamlit calls in here."""
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Theme colours, filled in by use_theme(). Each series list was checked for
# colour-vision-deficiency separation on its own surface.
SURFACE = GRID = INK = INK_MUTED = OFF = HOVER = WEAR = CRITICAL = GOOD = ""
SERIES: List[str] = []


def use_theme(theme: Dict, surface: str) -> None:
    global SURFACE, GRID, INK, INK_MUTED, OFF, HOVER, SERIES, WEAR, CRITICAL, GOOD
    SURFACE, GRID, INK, INK_MUTED = surface, theme["grid"], theme["ink"], theme["muted"]
    OFF, HOVER, SERIES, WEAR = theme["off"], theme["hover"], theme["series"], theme["series"][1]
    CRITICAL, GOOD = theme["critical"], theme["good"]


PANELS = [
    ("rewards", "Reward per episode"),
    ("margins", "Wear margin"),
    ("violations", "Violation rate"),
    ("replacements", "Replacement rate"),
]


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def smooth(values: List[float]) -> List[float]:
    """The original app's smoothing: rolling mean over 10% of the episodes, at least 10."""
    window = max(10, int(len(values) * 0.1))
    if len(values) < window:
        return list(values)
    return pd.Series(values).rolling(window=window, min_periods=1).mean().tolist()


def _style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        font=dict(color=INK, size=13),
        margin=dict(l=56, r=20, t=64 if legend else 40, b=44),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                    font=dict(color=INK)),
        hoverlabel=dict(bgcolor=HOVER, font=dict(color=INK)),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=INK_MUTED, activecolor=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED),
                     title_font=dict(color=INK_MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED),
                     title_font=dict(color=INK_MUTED))
    return fig


def training_curves(runs: List[Dict], height: int = 560) -> go.Figure:
    """
    Four panels of learning curves, one colour per run.
    runs: [{'name', 'color', 'metrics', 't_ss'?, 'sigma_ss'?}, ...]
    Raw values sit faintly behind the smoothed lines for up to two runs.
    """
    multi = len(runs) > 1
    fig = make_subplots(rows=2, cols=2, subplot_titles=[title for _, title in PANELS],
                        horizontal_spacing=0.08, vertical_spacing=0.16)
    for run in runs:
        color = run["color"]
        for i, (key, _) in enumerate(PANELS):
            pos = dict(row=i // 2 + 1, col=i % 2 + 1)
            values = [float(v) for v in run["metrics"][key]]
            x = list(range(1, len(values) + 1))
            if len(runs) <= 2:
                fig.add_trace(go.Scatter(x=x, y=values, mode="lines", opacity=0.3, line=dict(color=color, width=1),
                                         legendgroup=run["name"], showlegend=False, hoverinfo="skip"), **pos)
            fig.add_trace(go.Scatter(x=x, y=smooth(values), mode="lines", name=run["name"],
                                     line=dict(color=color, width=2.5), legendgroup=run["name"],
                                     showlegend=multi and i == 0, hovertemplate="%{y:.2f}"), **pos)

        # STEP 1: before this episode the agent had not learned anything yet.
        first_update = run["metrics"].get("first_update")
        if first_update:
            label = dict(annotation_text=f"first learning update, episode {first_update}",
                         annotation_position="top left", annotation_font=dict(color=INK, size=11)) if not multi else {}
            fig.add_vline(x=first_update, line_dash="dash", line_color=INK if not multi else color, line_width=1.2,
                          row=1, col=1, **label)

        # The steady-state band is only readable for a single run.
        t_ss, sigma = run.get("t_ss"), run.get("sigma_ss")
        margins = [float(v) for v in run["metrics"]["margins"]]
        if not multi and t_ss and t_ss < len(margins) - 1:
            start = int(t_ss)
            mean = float(np.mean(margins[start:]))
            fig.add_vline(x=start, line_dash="dot", line_color=INK_MUTED, line_width=1,
                          annotation_text=f"T_ss = {start}", annotation_position="top right",
                          annotation_font=dict(color=INK_MUTED, size=11), row=1, col=2)
            if sigma is not None:
                fig.add_shape(type="rect", x0=start, x1=len(margins), y0=mean - sigma, y1=mean + sigma,
                              fillcolor=rgba(color, 0.18), line_width=0, layer="below", row=1, col=2)

    fig.update_xaxes(title_text="Episode", row=2)
    fig.update_yaxes(range=[-0.05, 1.05], row=2)
    # Fixed, because a long label near the left edge would otherwise stretch the axis below zero.
    fig.update_xaxes(range=[1, max(2, max(len(r["metrics"]["rewards"]) for r in runs))])
    _style(fig, height, legend=multi)
    if multi:
        # Keep the legend clear of the panel titles.
        fig.update_layout(margin=dict(t=90), legend=dict(y=1.09))
    fig.update_annotations(font_size=13)
    fig.update_layout(hovermode="x unified")
    return fig


def wear_curve(data: pd.DataFrame, threshold: float, height: int = 300) -> go.Figure:
    """Tool wear over the run, with the wear threshold."""
    fig = go.Figure(go.Scatter(y=data["tool_wear"], mode="lines", line=dict(color=WEAR, width=2),
                               hovertemplate="step %{x}<br>wear %{y:.1f}<extra></extra>"))
    fig.add_hline(y=threshold, line_dash="dot", line_color=CRITICAL, line_width=1.5,
                  annotation_text=f"threshold {threshold:g}", annotation_position="top left",
                  annotation_font=dict(color=INK))
    fig.update_xaxes(title_text="Step")
    fig.update_yaxes(title_text="Tool wear")
    return _style(fig, height)


def sensor_grid(data: pd.DataFrame, features: List[str]) -> go.Figure:
    """One small panel per sensor channel, coloured by sensor family."""
    def family_color(name: str) -> str:
        n = name.lower()
        if "vib" in n:
            return SERIES[0]
        if "sound" in n or "acoustic" in n:
            return SERIES[3]
        if "current" in n:
            return SERIES[4]
        return SERIES[5]

    cols = 3
    rows = max(1, -(-len(features) // cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=features,
                        horizontal_spacing=0.06, vertical_spacing=0.32 / rows)
    for i, name in enumerate(features):
        fig.add_trace(go.Scatter(y=data[name], mode="lines", name=name,
                                 line=dict(color=family_color(name), width=1),
                                 hovertemplate="step %{x}<br>%{y:.3f}<extra></extra>"),
                      row=i // cols + 1, col=i % cols + 1)
    _style(fig, 190 * rows + 40)
    fig.update_annotations(font_size=12)
    return fig


def evaluation(result: Dict) -> go.Figure:
    """Tool wear, threshold, the AR band and the replacements that the evaluation reports."""
    steps, wear = result["timesteps"], result["tool_wear"]
    threshold, lower, upper = result["wear_threshold"], result["IAR_lower"], result["IAR_upper"]
    first = result["t_FR"]
    fig = go.Figure()
    fig.add_shape(type="rect", xref="x domain", x0=0, x1=1, y0=lower, y1=upper,
                  fillcolor=rgba(GOOD, 0.14), line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=steps, y=wear, mode="lines", name="Tool wear", line=dict(color=WEAR, width=2),
                             hovertemplate="step %{x}<br>wear %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[steps[0], steps[-1]], y=[threshold, threshold], mode="lines",
                             name=f"Threshold ({threshold:g})", hoverinfo="skip",
                             line=dict(color=CRITICAL, width=1.5, dash="dot")))
    idx = np.where(np.array(result["actions"]) == 0)[0]
    if len(idx):
        fig.add_trace(go.Scatter(x=idx, y=np.array(wear)[idx], mode="markers", name="Tool replacement",
                                 marker=dict(symbol="diamond", size=9, color=rgba(SERIES[0], 0.55)),
                                 hovertemplate="replace at step %{x}<br>wear %{y:.1f}<extra></extra>"))
    fig.add_annotation(xref="x domain", x=0.005, y=upper, text=f"AR band {lower:.0f} to {upper:.0f}",
                       showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=INK_MUTED, size=12))
    if first is not None:
        fig.add_vline(x=first, line_color=INK, line_width=1, line_dash="dash")
        fig.add_annotation(x=first, y=min(wear), text=f"first replacement, step {first}", showarrow=False,
                           xanchor="right", xshift=-6, yanchor="bottom", font=dict(color=INK))
    fig.update_yaxes(title_text="Tool wear")
    fig.update_xaxes(title_text="Step", range=[steps[0] - 0.5, steps[-1] + 0.5])
    return _style(fig, 500, legend=True)
