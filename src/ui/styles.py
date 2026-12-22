"""Minimal, modern SaaS stylesheet injected into the Streamlit app."""

from __future__ import annotations

import streamlit as st

COLORS = {
    "primary": "#4F46E5",
    "primary_hover": "#4338CA",
    "primary_soft": "#EEF2FF",
    "positive": "#16A34A",
    "positive_soft": "#DCFCE7",
    "positive_text": "#166534",
    "negative": "#DC2626",
    "negative_soft": "#FEE2E2",
    "negative_text": "#991B1B",
    "neutral": "#D97706",
    "neutral_slate": "#64748B",
    "neutral_soft": "#FEF3C7",
    "neutral_text": "#92400E",
    "slate_soft": "#F1F5F9",
    "slate_text": "#334155",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#64748B",
}

SENTIMENT_COLOR_MAP = {
    "Positive": COLORS["positive"],
    "Negative": COLORS["negative"],
    "Neutral": COLORS["neutral"],
}


def inject_saas_css() -> None:
    """Apply clean SaaS typography, card surfaces, spacing, and responsive styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F172A;
        }

        .stApp {
            background-color: #F8FAFC;
        }

        /* Clean container width and spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1380px;
        }

        /* Hide default Streamlit footer and reduce top bar noise */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background-color: rgba(248, 250, 252, 0.85);
            backdrop-filter: blur(6px);
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        /* Sidebar brand block */
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.35rem 0.4rem 1.05rem 0.4rem;
            margin-bottom: 0.6rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .brand-icon {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background-color: #4F46E5;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            flex-shrink: 0;
        }
        .brand-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .brand-sub {
            font-size: 0.72rem;
            color: #64748B;
            font-weight: 500;
        }

        /* Navigation radio transformed into clean sidebar menu */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            display: flex;
            align-items: center;
            padding: 0.52rem 0.75rem;
            border-radius: 8px;
            margin-bottom: 0.1rem;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, color 0.15s ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #F1F5F9;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #EEF2FF;
            border-color: #E0E7FF;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.875rem;
            font-weight: 500;
            color: #334155;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #4338CA;
            font-weight: 600;
        }
        /* Hide radio circle indicator */
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }

        .sidebar-footer {
            margin-top: 1.25rem;
            padding: 0.75rem;
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            font-size: 0.75rem;
            color: #64748B;
            line-height: 1.45;
        }

        /* Page header */
        .page-header {
            margin-bottom: 1.25rem;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .page-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
        }
        .page-subtitle {
            font-size: 0.9rem;
            color: #64748B;
            margin: 0.25rem 0 0 0;
            line-height: 1.4;
        }

        /* KPI Cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.4rem;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.3rem;
        }

        /* Bordered Streamlit containers -> crisp SaaS cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 0.15rem 0.25rem;
        }

        /* Section titles inside cards */
        .card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0 0 0.15rem 0;
        }
        .card-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin: 0 0 0.75rem 0;
        }

        /* Sentiment badges & aspect chips */
        .badge {
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            line-height: 1.2;
            white-space: nowrap;
        }
        .badge-positive { background-color: #DCFCE7; color: #166534; }
        .badge-negative { background-color: #FEE2E2; color: #991B1B; }
        .badge-neutral  { background-color: #FEF3C7; color: #92400E; }
        .badge-indigo   { background-color: #EEF2FF; color: #4338CA; }
        .badge-slate    { background-color: #F1F5F9; color: #334155; }

        .aspect-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.68rem;
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 500;
            margin: 0.2rem 0.35rem 0.2rem 0;
            border: 1px solid #E2E8F0;
            background-color: #FFFFFF;
        }
        .aspect-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Empty state box */
        .empty-state {
            background-color: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 2.2rem 1.5rem;
            text-align: center;
            margin: 0.5rem 0;
        }
        .empty-title {
            font-size: 1rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.35rem;
        }
        .empty-desc {
            font-size: 0.875rem;
            color: #64748B;
            max-width: 480px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* Review feed row */
        .review-row {
            padding: 0.72rem 0.1rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .review-row:last-child {
            border-bottom: none;
        }
        .review-meta {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.3rem;
            flex-wrap: wrap;
        }
        .review-text {
            font-size: 0.875rem;
            color: #1E293B;
            line-height: 1.45;
        }

        /* Buttons */
        div.stButton > button[kind="primary"] {
            background-color: #4F46E5;
            border-color: #4F46E5;
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.875rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #4338CA;
            border-color: #4338CA;
        }
        div.stButton > button {
            border-radius: 8px;
            font-weight: 500;
            font-size: 0.875rem;
        }

        /* Responsive adjustments */
        @media (max-width: 900px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1rem;
            }
            .kpi-value {
                font-size: 1.35rem;
            }
            .page-title {
                font-size: 1.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
