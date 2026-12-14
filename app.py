from base64 import b64encode
from pathlib import Path
from zipfile import ZipFile

import streamlit as st

st.set_page_config(page_title="SeismoID — Simulator Gempa Susulan", layout="wide")

# Baca aset dari paket V4 yang disimpan bersama app.py.
with ZipFile(Path(__file__).with_name("SeismoID.zip")) as src:
    html = src.read("index.html").decode("utf-8")
    for name in ("data.js", "map.js"):
        js = src.read(name).decode("utf-8")
        html = html.replace(f"<script src={name}></script>", f"<script>{js}</script>")
    font = b64encode(src.read("font.ttf")).decode("ascii")
    html = html.replace("url(font.ttf)", f"url(data:font/ttf;base64,{font})")

st.iframe(html, height="content")
