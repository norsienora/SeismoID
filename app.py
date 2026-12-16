from base64 import b64encode
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SeismoID — Simulator Gempa Susulan", layout="wide")

WEB_DIR = Path(__file__).with_name("web")

html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
for name in ("data.js", "map.js"):
    js = (WEB_DIR / name).read_text(encoding="utf-8")
    html = html.replace(f"<script src={name}></script>", f"<script>{js}</script>")

font = b64encode((WEB_DIR / "font.ttf").read_bytes()).decode("ascii")
html = html.replace("url(font.ttf)", f"url(data:font/ttf;base64,{font})")

st.iframe(html, height="content")
