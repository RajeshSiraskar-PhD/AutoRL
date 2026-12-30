"""Colour themes. One place for every colour that the app and its charts use."""
from streamlit import config

THEMES = {
    "dark": {
        "label": "Dark", "base": "dark",
        "background": "#191B29", "panel": "#1F2233", "ink": "#EDE8DC", "muted": "#A5A8BC",
        "border": "#363A52", "grid": "#2F334A", "off": "#2F334A", "hover": "#2A2E44",
        "primary": "#178383", "accent_text": "#8ADAD5", "tint": "#1D3F48",
        "critical": "#EB6263", "good": "#0AAC23",
        "series": ["#22A5A0", "#E8792F", "#8B8DF0", "#BE9010", "#DD5A93", "#4A9FE0"],
    },
    "lagoon": {
        "label": "Lagoon (light, blue-green)", "base": "light",
        "background": "#F5FAFB", "panel": "#E4F1F2", "ink": "#0E3239", "muted": "#48686E",
        "border": "#BFD9DB", "grid": "#E1ECED", "off": "#DCE8E9", "hover": "#FFFFFF",
        "primary": "#0A7680", "accent_text": "#07616A", "tint": "#C9E8E8",
        "critical": "#C62F3B", "good": "#15803D",
        "series": ["#00929B", "#C8601A", "#5B5BD0", "#A87A00", "#C0407A", "#2F86D1"],
    },
    "coffee": {
        "label": "Coffee (light, warm)", "base": "light",
        "background": "#FAF6EF", "panel": "#F0E7DA", "ink": "#38261B", "muted": "#725D4D",
        "border": "#D8C7B1", "grid": "#EDE4D7", "off": "#E6DACA", "hover": "#FFFDF9",
        "primary": "#7B4B2E", "accent_text": "#6A3D22", "tint": "#E8D3BC",
        "critical": "#BE2F2F", "good": "#3F7D3A",
        "series": ["#00929B", "#B4551A", "#5E6BC0", "#8F7A00", "#B8406F", "#3E86C6"],
    },
}
DEFAULT = "dark"
_active = None


def active():
    return _active or DEFAULT


def colors():
    return THEMES[active()]


def chart_surface(theme):
    """Charts sit on white in the light themes and on the panel colour in the dark one."""
    return theme["panel"] if theme["base"] == "dark" else theme["hover"]


def apply(name):
    """Hand the theme to Streamlit. Returns True if it changed, so the page needs a rerun to show it."""
    global _active
    if name == _active:
        return False
    _active = name
    t = THEMES[name]
    options = {
        "base": t["base"], "primaryColor": t["primary"], "backgroundColor": t["background"],
        "secondaryBackgroundColor": t["panel"], "textColor": t["ink"], "linkColor": t["accent_text"],
        "borderColor": t["border"], "dataframeBorderColor": t["border"],
        "dataframeHeaderBackgroundColor": t["panel"],
        "baseRadius": "6px", "showWidgetBorder": True,
        "sidebar.backgroundColor": t["panel"], "sidebar.secondaryBackgroundColor": t["background"],
    }
    for key, value in options.items():
        config.set_option(f"theme.{key}", value)
    return True


def css():
    """The few colours that Streamlit's theme settings do not reach."""
    t = colors()
    return f"""
    <style>
    .stMainBlockContainer {{ padding-top: 4.5rem; }}
    section[data-testid="stSidebar"][aria-expanded="true"] {{ min-width: 330px; }}
    button[data-testid="stBaseButton-pillsActive"] p,
    button[data-testid="stBaseButton-segmented_controlActive"] p {{ color: {t['accent_text']}; }}
    .wear-line {{ stroke-dasharray: 1; animation: wear-draw 1.8s ease-out; }}
    @keyframes wear-draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
    @media (prefers-reduced-motion: reduce) {{ .wear-line {{ animation: none; }} }}
    </style>
    """
