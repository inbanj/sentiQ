"""Reusable HTML/Streamlit UI components following the SaaS design system."""

from __future__ import annotations

import html

import streamlit as st

from src.ui.styles import COLORS


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_color: str | None = None,
) -> None:
    value_style = f' style="color:{accent_color};"' if accent_color else ""
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value"{value_style}>{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<p class="card-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <p class="card-title">{html.escape(title)}</p>
        {sub_html}
        """,
        unsafe_allow_html=True,
    )


def sentiment_badge_html(sentiment: str, text_override: str | None = None) -> str:
    cls_map = {
        "Positive": "badge-positive",
        "Negative": "badge-negative",
        "Neutral": "badge-neutral",
    }
    badge_cls = cls_map.get(sentiment, "badge-slate")
    label = text_override or sentiment
    return f'<span class="badge {badge_cls}">{html.escape(label)}</span>'


def aspect_chips_html(aspects: list[tuple[str, str, float | None]]) -> str:
    """Render inline aspect chips from (aspect, sentiment, optional_confidence)."""
    if not aspects:
        return '<span style="font-size:0.82rem;color:#64748B;">No distinct aspects detected.</span>'

    color_map = {
        "Positive": COLORS["positive"],
        "Negative": COLORS["negative"],
        "Neutral": COLORS["neutral"],
    }
    chips: list[str] = []
    for aspect, sentiment, conf in aspects:
        dot_color = color_map.get(sentiment, COLORS["neutral_slate"])
        conf_text = f" · {conf * 100:.0f}%" if conf is not None else ""
        chips.append(
            f'<span class="aspect-chip">'
            f'<span class="aspect-dot" style="background:{dot_color};"></span>'
            f'<strong>{html.escape(aspect)}</strong>'
            f'<span style="color:#64748B;">{html.escape(sentiment)}{conf_text}</span>'
            f'</span>'
        )
    return "".join(chips)


def render_empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-title">{html.escape(title)}</div>
            <div class="empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_review_feed_item(
    *,
    product: str,
    sentiment: str,
    confidence: float,
    review_text: str,
    timestamp: str,
) -> None:
    preview = review_text if len(review_text) <= 220 else review_text[:220].rstrip() + "…"
    st.markdown(
        f"""
        <div class="review-row">
            <div class="review-meta">
                <div>
                    <span class="badge badge-indigo">{html.escape(product)}</span>
                    {sentiment_badge_html(sentiment)}
                    <span style="font-size:0.75rem;color:#64748B;margin-left:0.35rem;">{confidence * 100:.1f}% conf.</span>
                </div>
                <span style="font-size:0.74rem;color:#94A3B8;">{html.escape(str(timestamp)[:16])}</span>
            </div>
            <div class="review-text">{html.escape(preview)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
