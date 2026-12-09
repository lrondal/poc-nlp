"""Blocky, pixel-art look for the Streamlit app: grass and dirt background, stone buttons, inventory panels.

Pure CSS (no image files): the textures are drawn with gradients, the pixel fonts come from Google Fonts
with a monospace fallback when offline.
"""

import streamlit as st

FONTS = "https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap"

# Palette
GRASS, GRASS_DARK = "#5d9c3a", "#3f7a26"
DIRT, DIRT_DARK, DIRT_LIGHT = "#866043", "#5f4230", "#9b7653"
STONE, STONE_LIGHT, STONE_DARK = "#7d7d7d", "#a8a8a8", "#4a4a4a"
PANEL, PANEL_LIGHT, PANEL_DARK = "#c6c6c6", "#ffffff", "#555555"
XP, XP_DARK = "#80ff20", "#3c8a0c"
TEXT_SHADOW = "2px 2px 0 #3f3f3f"


def _bevel(light: str, dark: str, size: int = 3) -> str:
    """Raised-block borders: light top-left, dark bottom-right, black outline."""
    return f"inset {size}px {size}px 0 {light}, inset -{size}px -{size}px 0 {dark}, 0 0 0 2px #000"


CSS = f"""
@import url('{FONTS}');

/* ---------- fonts ---------- */
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {{
    font-family: 'VT323', 'Courier New', monospace !important;
    font-size: 1.25rem;
}}
.stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp [data-baseweb="tab"] p, .stApp [role="tab"] p {{
    font-family: 'Press Start 2P', 'Courier New', monospace !important;
    font-family: 'Press Start 2P', 'Courier New', monospace !important;
    letter-spacing: 0;
}}
.stApp * {{ border-radius: 0 !important; image-rendering: pixelated; }}

/* ---------- world: grass strip on top of a dirt block pattern ---------- */
.stApp {{
    background-color: {DIRT};
    background-image:
        linear-gradient({GRASS} 0 28px, {GRASS_DARK} 28px 36px, transparent 36px),
        linear-gradient(45deg, {DIRT_DARK} 25%, transparent 25% 75%, {DIRT_DARK} 75%),
        linear-gradient(45deg, {DIRT_DARK} 25%, transparent 25% 75%, {DIRT_DARK} 75%),
        linear-gradient(90deg, {DIRT_LIGHT} 2px, transparent 2px);
    background-size: 100% 36px, 16px 16px, 16px 16px, 48px 48px;
    background-position: 0 0, 0 36px, 8px 44px, 0 36px;
    background-repeat: repeat-x, repeat, repeat, repeat;
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- main area: an inventory panel ---------- */
[data-testid="stMainBlockContainer"] {{
    background: {PANEL};
    box-shadow: {_bevel(PANEL_LIGHT, PANEL_DARK, 4)};
    margin-top: 4rem;
    margin-bottom: 3rem;
    padding: 2.5rem 2rem;
    color: #3f3f3f;
}}
.stApp h1 {{
    font-size: 1.6rem !important;
    line-height: 1.5;
    color: #fcfc54;
    text-shadow: 3px 3px 0 #3f3f00;
    text-align: center;
}}
.stApp h2, .stApp h3 {{ font-size: 1rem !important; color: #3f3f3f; }}

/* ---------- sidebar: a stone wall ---------- */
[data-testid="stSidebar"] {{
    background-color: {STONE};
    background-image:
        linear-gradient(90deg, {STONE_DARK} 2px, transparent 2px),
        linear-gradient({STONE_DARK} 2px, transparent 2px),
        linear-gradient(45deg, {STONE_LIGHT}22 25%, transparent 25% 75%, {STONE_LIGHT}22 75%);
    background-size: 64px 32px, 64px 32px, 12px 12px;
    border-right: 4px solid #000;
}}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    background: {PANEL};
    box-shadow: {_bevel(PANEL_LIGHT, PANEL_DARK)};
    margin: 0.6rem;
    padding: 1rem 0.8rem !important;
}}
[data-testid="stSidebar"] * {{ color: #3f3f3f; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label {{ font-size: 1.15rem; line-height: 1.2; }}
.stApp button[kind] {{ white-space: nowrap; }}
[data-testid="stSidebar"] button[kind], [data-testid="stSidebar"] button[kind] * {{ color: #ffffff !important; font-size: 0.6rem !important; }}

/* ---------- buttons: stone blocks ---------- */
.stApp button[kind], .stApp [data-testid="stBaseButton-secondary"],
.stApp [data-testid="stBaseButton-secondaryFormSubmit"], .stApp [data-testid="stBaseButton-primary"] {{
    background: {STONE} !important;
    color: #ffffff !important;
    text-shadow: {TEXT_SHADOW};
    border: none !important;
    box-shadow: {_bevel(STONE_LIGHT, STONE_DARK)};
    font-size: 0.7rem !important;
    padding: 0.8rem 1.2rem !important;
    transition: none;
}}
.stApp button[kind]:hover:not(:disabled) {{
    background: #7b8fc7 !important;
    color: #ffffa0 !important;
    box-shadow: {_bevel("#a5b5e0", "#4a5a8a")};
}}
.stApp button[kind]:active:not(:disabled) {{ box-shadow: {_bevel(STONE_DARK, STONE_LIGHT)}; }}
.stApp button[kind]:disabled {{ background: #5a5a5a !important; color: #a0a0a0 !important; }}
.stApp button[kind] p {{ font-family: inherit !important; font-size: inherit !important; }}

/* ---------- inputs: dark sunken slots ---------- */
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div, .stApp [data-testid="stFileUploaderDropzone"] {{
    background: #1e1e1e !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: inset 3px 3px 0 #000, inset -3px -3px 0 #8b8b8b !important;
    caret-color: {XP};
}}
.stApp [data-baseweb="input"], .stApp [data-baseweb="textarea"], .stApp [data-baseweb="base-input"] {{
    background: transparent !important;
    border: none !important;
}}
.stApp [data-baseweb="select"] * {{ color: #ffffff !important; background: #1e1e1e !important; }}
.stApp [data-testid="stFileUploaderDropzone"] * {{ color: #e0e0e0 !important; }}

/* ---------- tabs: hotbar slots ---------- */
.stApp [data-baseweb="tab-list"], .stApp [role="tablist"] {{ gap: 8px; background: transparent; border: none !important; }}
.stApp [data-baseweb="tab"], .stApp [role="tab"] {{
    background: #8b8b8b !important;
    box-shadow: {_bevel("#b0b0b0", "#373737")};
    padding: 0.7rem 1rem !important;
}}
.stApp [data-baseweb="tab"] p, .stApp [role="tab"] p {{
    font-family: 'Press Start 2P', 'Courier New', monospace !important; font-size: 0.65rem !important; color: #ffffff; text-shadow: {TEXT_SHADOW}; }}
.stApp [data-baseweb="tab"][aria-selected="true"], .stApp [role="tab"][aria-selected="true"] {{
    background: {GRASS} !important;
    box-shadow: inset 0 0 0 3px #ffffff, 0 0 0 2px #000;
}}
.stApp [data-baseweb="tab-highlight"], .stApp [data-baseweb="tab-border"] {{ display: none; }}
.stApp [role="tab"]::after, .stApp [role="tab"]::before {{ display: none !important; }}

/* ---------- slider and score bars: experience bars ---------- */
.stApp [data-testid="stSlider"] [role="slider"] {{
    background: {STONE} !important;
    box-shadow: {_bevel(STONE_LIGHT, STONE_DARK, 2)};
    width: 16px; height: 24px;
}}
.stApp [data-testid="stProgressBarTrack"] {{
    background: #1e1e1e !important;
    height: 14px !important;
    box-shadow: 0 0 0 2px #000;
}}
.stApp [data-testid="stProgressBarTrack"] > div {{
    background: repeating-linear-gradient(90deg, {XP} 0 18px, {XP_DARK} 18px 20px) !important;
    height: 100% !important;
}}

/* ---------- tags: little grass blocks ---------- */
.stApp [data-testid="stMarkdownContainer"] span[style*="background-color"] {{  /* st.badge */
    display: inline-block;
    background: linear-gradient({GRASS} 0 40%, {DIRT} 40%) !important;
    color: #ffffff !important;
    text-shadow: {TEXT_SHADOW};
    box-shadow: {_bevel("#ffffff44", "#00000055", 2)};
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.65rem !important;
    padding: 0.5rem 0.7rem !important;
}}

/* ---------- messages: signs and tooltips ---------- */
.stApp [data-testid="stAlert"] > div {{
    background: #100010 !important;
    color: #ffffff !important;
    box-shadow: inset 0 0 0 3px #2a0b5e, 0 0 0 2px #000;
}}
.stApp [data-testid="stAlert"] * {{ color: #ffffff !important; }}
.stApp [data-testid="stAlertContentError"] * {{ color: #ff6060 !important; }}

/* ---------- tables: chest contents ---------- */
.stApp [data-testid="stDataFrame"] {{ box-shadow: {_bevel(PANEL_LIGHT, PANEL_DARK)}; padding: 4px; background: #8b8b8b; }}

.stApp code {{ background: #3f3f3f; color: {XP}; font-family: 'VT323', monospace; }}
"""


def apply_theme() -> None:
    """Injects the theme into the current page. Call it once per run, after `st.set_page_config`."""
    st.html(f"<style>{CSS}</style>")
