"""Idioma de la interfaz (español o inglés).

Cada texto se escribe en los dos idiomas junto al código que lo usa: t("texto en español", "English text").
El idioma vive en st.session_state["lang"] y en la URL (?lang=es), para poder compartir el enlace en español.
El idioma por defecto es inglés.
"""
import streamlit as st

LANGUAGES = {"en": "English", "es": "Español"}
DEFAULT = "en"


def init_language():
    """Toma el idioma de la URL en la primera ejecución. Llamar antes del primer t()."""
    if "lang" not in st.session_state:
        requested = st.query_params.get("lang", DEFAULT)
        st.session_state.lang = requested if requested in LANGUAGES else DEFAULT


def lang():
    return st.session_state.get("lang", DEFAULT)


def t(es, en):
    """Devuelve el texto en el idioma activo."""
    return en if lang() == "en" else es


def language_selector():
    """Selector de idioma para la barra lateral; sincroniza la URL."""
    def sync():
        st.query_params["lang"] = st.session_state.lang

    st.radio("Idioma · Language", list(LANGUAGES), format_func=LANGUAGES.get, key="lang", horizontal=True,
             on_change=sync)
