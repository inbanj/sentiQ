"""AI-Powered Product Review Intelligence Platform (Streamlit entry point).

Preserves the original TF-IDF + Logistic Regression sentiment model while
delivering a modern SaaS analytics dashboard with Aspect-Based Sentiment
Analysis, Bulk CSV/Excel Analysis, Product Comparison, Groq AI Summaries,
SQLite persistence, and full model evaluation reporting.
"""

from __future__ import annotations

import streamlit as st

from src.ml.aspect_analyzer import get_aspect_service
from src.ml.sentiment_model import get_sentiment_service
from src.services.analysis_service import get_database
from src.ui.pages.analyze_review import render_analyze_review_page
from src.ui.pages.aspect_analysis import render_aspect_analysis_page
from src.ui.pages.bulk_analysis import render_bulk_analysis_page
from src.ui.pages.comparison import render_comparison_page
from src.ui.pages.dashboard import render_dashboard_page
from src.ui.pages.reports_history import render_reports_history_page
from src.ui.pages.settings import render_settings_page
from src.ui.styles import inject_saas_css

st.set_page_config(
    page_title="SentiQ · AI Product Review Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    ("Dashboard", "📊  Dashboard", render_dashboard_page),
    ("Analyze Review", "🔎  Analyze Review", render_analyze_review_page),
    ("Bulk Analysis", "📂  Bulk Analysis", render_bulk_analysis_page),
    ("Aspect Analysis", "🧩  Aspect Analysis", render_aspect_analysis_page),
    ("Product Comparison", "⚖️  Product Comparison", render_comparison_page),
    ("Reports and History", "🗂️  Reports and History", render_reports_history_page),
    ("Settings", "⚙️  Settings", render_settings_page),
]


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-wrap">
                <div class="brand-icon">SQ</div>
                <div>
                    <div class="brand-title">SentiQ</div>
                    <div class="brand-sub">Review Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [item[1] for item in NAV_ITEMS]
        selected_label = st.radio(
            "Navigation",
            options=labels,
            index=0,
            label_visibility="collapsed",
            key="sidebar_nav",
        )

        # Compact live status footer (real counts from SQLite)
        try:
            stats = get_database().get_db_stats()
            model_meta = get_sentiment_service().get_model_metadata()
            absa_status = get_aspect_service().get_backend_status()
            absa_short = "HF Transformer" if absa_status["hf_loaded"] else (
                "HF Ready" if absa_status["hf_dependencies_installed"] else "TF-IDF Clause"
            )
            st.markdown(
                f"""
                <div class="sidebar-footer">
                    <div style="font-weight:600;color:#0F172A;margin-bottom:0.25rem;">System Status</div>
                    <div>Reviews stored: <strong>{stats['reviews_count']:,}</strong></div>
                    <div>Products tracked: <strong>{stats['products_count']:,}</strong></div>
                    <div>Classifier: <strong>{model_meta['model_type']}</strong></div>
                    <div>ABSA: <strong>{absa_short}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception:
            pass

    for key, label, _ in NAV_ITEMS:
        if label == selected_label:
            return key
    return "Dashboard"


def main() -> None:
    inject_saas_css()
    active_key = _render_sidebar()

    for key, _, renderer in NAV_ITEMS:
        if key == active_key:
            renderer()
            return


if __name__ == "__main__":
    main()
