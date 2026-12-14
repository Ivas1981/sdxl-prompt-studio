from __future__ import annotations

from pathlib import Path

import streamlit as st

BUILD = "2026-12-14"
try:
    THEME_CSS = (Path(__file__).parent / "assets" / "theme.css").read_text(encoding="utf-8")
except OSError:
    # A missing assets/ directory (e.g. a trimmed deployment) must not break
    # the whole app on import; Streamlit's default theme still applies.
    THEME_CSS = ""


def inject_theme() -> None:
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", status: str = "") -> None:
    badge = ""
    if status:
        cls = {"ok": "ok", "warn": "warn", "err": "err"}.get(status.lower(), "")
        badge = f'<span class="sp-badge {cls}">{status}</span>'
    st.markdown(
        f'<div class="sp-header"><div><h1>{title}</h1>'
        f'<div class="sp-sub">{subtitle}</div></div>{badge}</div>',
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f"### {title}")