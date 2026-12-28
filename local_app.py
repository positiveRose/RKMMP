"""Streamlit entry point used only by the authenticated Local launcher."""
import streamlit as st

from src.local_runtime import current
from src.local_ui import Site

st.set_page_config(page_title="РКММП • Локальная библиотека", page_icon="🎙️", layout="wide")
Site(current()).run()
