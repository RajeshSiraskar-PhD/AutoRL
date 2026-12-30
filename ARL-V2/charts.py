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
    ("score", "Score (higher is better)"),
    ("wear", "Wear at replacement"),
    ("reward", "Reward for a full tool run"),
    ("violations", "Share of tools overrun"),
]


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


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


def training_curves(runs: List[Dict], threshold: float, height: int = 560) -> go.Figure:
    """
    Four panels of progress on the training tools.
    runs: [{'name', 'color', 'histories': one per seed}, ...]. Bold line = mean over seeds.
    """
    multi = len(runs) > 1
    fig = make_subplots(rows=2, cols=2, subplot_titles=[title for _, title in PANELS],
                        horizontal_spacing=0.08, vertical_spacing=0.16)
    fig.add_shape(type="rect", xref="x2 domain", x0=0, x1=1, yref="y2", y0=0.9 * threshold, y1=threshold,
                  fillcolor=rgba(GOOD, 0.14), line_width=0, layer="below")
    fig.add_hline(y=threshold, line_dash="dot", line_color=CRITICAL, line_width=1.5, row=1, col=2)
    for run in runs:
        histories = run["histories"]
        length = min(len(h["steps"]) for h in histories)
        x = histories[0]["steps"][:length]
        for i, (key, _) in enumerate(PANELS):
            pos = dict(row=i // 2 + 1, col=i % 2 + 1)
            if len(histories) > 1:
                for h in histories:
                    fig.add_trace(go.Scatter(x=h["steps"], y=h[key], mode="lines", opacity=0.25,
                                             line=dict(color=run["color"], width=1), legendgroup=run["name"],
                                             showlegend=False, hoverinfo="skip"), **pos)
            mean = np.mean([h[key][:length] for h in histories], axis=0)
            fig.add_trace(go.Scatter(x=x, y=mean, mode="lines", name=run["name"], legendgroup=run["name"],
                                     line=dict(color=run["color"], width=2.5), showlegend=multi and i == 0,
                                     hovertemplate="%{y:.2f}"), **pos)
    fig.update_xaxes(title_text="Training step", row=2)
    fig.update_yaxes(range=[-0.05, 1.05], row=1, col=1)
    fig.update_yaxes(range=[-0.05, 1.05], row=2, col=2)
    _style(fig, height, legend=multi)
    if multi:
        # Keep the legend clear of the panel titles.
        fig.update_layout(margin=dict(t=90), legend=dict(y=1.09))
    fig.update_annotations(font_size=13)
    fig.update_layout(hovermode="x unified")
    return fig


def wear_curves(tools: Dict[str, pd.Series], threshold: float, height: int = 320) -> go.Figure:
    """Wear of each training tool, with the threshold. Many tools share one colour, named on hover."""
    fig = go.Figure()
    distinct = len(tools) <= len(SERIES)
    for i, (name, wear) in enumerate(tools.items()):
        fig.add_trace(go.Scatter(y=wear, mode="lines", name=name,
                                 line=dict(color=SERIES[i] if distinct and len(tools) > 1 else WEAR, width=2),
                                 hovertemplate=f"{name}<br>step %{{x}}<br>wear %{{y:.1f}}<extra></extra>"))
    fig.add_hline(y=threshold, line_dash="dot", line_color=CRITICAL, line_width=1.5,
                  annotation_text=f"training threshold {threshold:g}", annotation_position="top left",
                  annotation_font=dict(color=INK))
    fig.update_xaxes(title_text="Step")
    fig.update_yaxes(title_text="Tool wear")
    return _style(fig, height, legend=distinct and len(tools) > 1)


def unseen_tools(rows: pd.DataFrame, names: List[str], threshold: float, window: float) -> go.Figure:
    """One row per agent or rule. Each dot is one unseen tool run."""
    fig = go.Figure()
    fig.add_vrect(x0=window, x1=threshold, fillcolor=rgba(GOOD, 0.16), line_width=0, layer="below")
    fig.add_vline(x=threshold, line_dash="dot", line_color=CRITICAL, line_width=1.5)
    for overran, label, color, symbol in ((False, "Replaced in time", SERIES[0], "circle"),
                                          (True, "Overran the tool", CRITICAL, "x")):
        part = rows[rows["Overran"] == overran]
        # A tool that was never replaced has no wear value, so it is drawn at the right edge.
        x = part["Wear at replacement"].fillna(threshold * 1.08)
        text = ["never replaced" if pd.isna(w) else f"replaced at wear {w:.0f}" for w in part["Wear at replacement"]]
        fig.add_trace(go.Scatter(x=x, y=part["Agent"], mode="markers", name=label, text=text, customdata=part["Tool"],
                                 marker=dict(color=color, symbol=symbol, size=11, opacity=0.8,
                                             line=dict(color=SURFACE, width=1)),
                                 hovertemplate="%{customdata}: %{text}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1])
    fig.update_xaxes(title_text="Tool wear when replaced (shaded = ideal window, crosses at the far right = never replaced)",
                     range=[0, threshold * 1.12])
    _style(fig, 110 + 46 * len(names), legend=True)
    fig.update_yaxes(tickfont=dict(color=INK), automargin=True)
    return fig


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
    """
    Top: wear, threshold, replacement window and counted replacements.
    Bottom: the agent's own output beside what the evaluation counted.
    """
    steps, wear = result["timesteps"], result["tool_wear"]
    counted = np.array(result["actions"]) == 0
    raw = np.array(result["raw_actions"]) == 0
    legacy = result["method"] == 1
    threshold = result["wear_threshold"]
    lower, upper = result["IAR_lower"], result["IAR_upper"]
    first = result.get("t_FR")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.82, 0.18], vertical_spacing=0.05)
    fig.add_shape(type="rect", xref="x domain", x0=0, x1=1, y0=lower, y1=upper,
                  fillcolor=rgba(GOOD, 0.14), line_width=0, layer="below", row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=wear, mode="lines", name="Tool wear", line=dict(color=WEAR, width=2),
                             hovertemplate="step %{x}<br>wear %{y:.1f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[steps[0], steps[-1]], y=[threshold, threshold], mode="lines",
                             name=f"Threshold ({threshold:g})", hoverinfo="skip",
                             line=dict(color=CRITICAL, width=1.5, dash="dot")), row=1, col=1)
    # V1 marked every counted signal. Now there is one decision, so there is one marker.
    idx = np.where(counted)[0] if legacy else np.array([first] if first is not None else [], dtype=int)
    if len(idx):
        fig.add_trace(go.Scatter(x=idx, y=np.array(wear)[idx], mode="markers", name="Counted replacement" if legacy else "Tool replaced",
                                 marker=dict(symbol="diamond", size=8 if legacy else 14,
                                             color=rgba(SERIES[0], 0.55 if legacy else 1)),
                                 hovertemplate="replace at step %{x}<br>wear %{y:.1f}<extra></extra>"),
                      row=1, col=1)
    fig.add_annotation(xref="x domain", x=0.005, y=upper, text=f"replacement window {lower:.0f} to {upper:.0f}",
                       showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(color=INK_MUTED, size=12), row=1, col=1)
    if first is not None:
        fig.add_vline(x=first, line_color=INK, line_width=1, line_dash="dash", row="all", col=1)
        fig.add_annotation(x=first, y=min(wear), text=f"replaced, step {first}", showarrow=False,
                           xanchor="right" if first > len(steps) / 2 else "left",
                           xshift=-6 if first > len(steps) / 2 else 6, yanchor="bottom", font=dict(color=INK), row=1, col=1)

    strip = np.vstack([counted.astype(int), raw.astype(int)])
    words = np.where(strip == 1, "replace", "continue")
    fig.add_trace(go.Heatmap(x=steps, y=["Counted" if legacy else "Tool replaced", "Agent output"], z=strip, zmin=0, zmax=1, ygap=3,
                             colorscale=[[0, OFF], [1, SERIES[0]]], showscale=False, text=words,
                             hovertemplate="%{y}, step %{x}: %{text}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Tool wear", row=1, col=1)
    fig.update_xaxes(title_text="Step (coloured in the strip = replace)", row=2, col=1)
    _style(fig, 560, legend=True)
    fig.update_yaxes(showgrid=False, row=2, col=1)
    fig.update_xaxes(range=[steps[0] - 0.5, steps[-1] + 0.5])
    fig.update_layout(margin=dict(l=100))
    return fig
