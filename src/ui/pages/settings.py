"""7. Settings page — API status, ABSA backend status, model metadata, and DB controls."""

from __future__ import annotations

import streamlit as st

from app_config.settings import load_settings
from src.ml.aspect_analyzer import get_aspect_service
from src.ml.sentiment_model import get_sentiment_service
from src.services.analysis_service import get_database
from src.services.llm_service import test_groq_connection
from src.ui.components import render_card_header, render_page_header


def render_settings_page() -> None:
    render_page_header(
        "Settings",
        "Inspect API connectivity, NLP/ABSA model status, preserved ML artifact details, and local SQLite storage.",
    )

    settings = load_settings()
    aspect_status = get_aspect_service().get_backend_status()
    model_meta = get_sentiment_service().get_model_metadata()
    db = get_database()
    db_stats = db.get_db_stats()

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header(
                "Groq API Integration",
                "Credentials are loaded strictly from environment variables (.env). API keys are never exposed.",
            )
            status_badge = (
                '<span class="badge badge-positive">Configured</span>'
                if settings.groq_configured
                else '<span class="badge badge-neutral">Not Configured</span>'
            )
            st.markdown(f"**Status:** {status_badge}", unsafe_allow_html=True)
            st.markdown(f"**Configured Model:** `{settings.groq_model}`")
            st.code(
                "# Add to .env (never commit)\n"
                "GROQ_API_KEY=your_groq_api_key_here\n"
                f"GROQ_MODEL={settings.groq_model}",
                language="bash",
            )
            if st.button("Test Groq Connection", key="btn_test_groq"):
                with st.spinner("Testing Groq API..."):
                    ok, msg = test_groq_connection()
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

    with c2:
        with st.container(border=True):
            render_card_header(
                "Aspect-Based Sentiment Analysis (ABSA)",
                "Supports pretrained Hugging Face transformers with graceful fallback to the existing TF-IDF model.",
            )
            hf_badge = (
                '<span class="badge badge-positive">Installed</span>'
                if aspect_status["hf_dependencies_installed"]
                else '<span class="badge badge-slate">Optional — Not Installed</span>'
            )
            pos_badge = (
                '<span class="badge badge-positive">Available</span>'
                if aspect_status["pos_tagger_available"]
                else '<span class="badge badge-neutral">Structural Fallback</span>'
            )
            st.markdown(f"**Active Backend:** `{aspect_status['active_backend']}`")
            st.markdown(f"**Configured HF Model:** `{aspect_status['configured_model']}`")
            st.markdown(f"**Transformers + PyTorch:** {hf_badge}", unsafe_allow_html=True)
            st.markdown(f"**NLTK POS Tagger:** {pos_badge}", unsafe_allow_html=True)
            if not aspect_status["hf_dependencies_installed"]:
                st.code("pip install transformers torch sentencepiece protobuf", language="bash")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            render_card_header("Preserved ML Pipeline", "Live metadata inspected from Joblib artifacts.")
            st.markdown(
                f"- **Classifier:** `{model_meta['model_type']}` ({model_meta['model_file']}, {model_meta['model_size_kb']} KB)\n"
                f"- **Vectorizer:** `{model_meta['vectorizer_type']}` ({model_meta['vectorizer_file']}, {model_meta['vectorizer_size_kb']} KB)\n"
                f"- **Classes:** `{', '.join(model_meta['classes'])}`\n"
                f"- **Vocabulary Size:** `{model_meta['vocab_size']:,}`\n"
                f"- **N-gram Range:** `{model_meta['ngram_range']}`\n"
                f"- **Probability Support:** `{'Yes (predict_proba)' if model_meta['supports_probabilities'] else 'No'}`"
            )

    with c4:
        with st.container(border=True):
            render_card_header("SQLite Storage Management", "Persistent local database for real review analytics.")
            st.markdown(
                f"- **Database Path:** `{db_stats['db_path']}`\n"
                f"- **File Size:** `{db_stats['size_kb']} KB`\n"
                f"- **Stored Reviews:** `{db_stats['reviews_count']:,}`\n"
                f"- **Extracted Aspect Mentions:** `{db_stats['aspects_count']:,}`\n"
                f"- **Tracked Products:** `{db_stats['products_count']:,}`\n"
                f"- **Bulk Upload Jobs:** `{db_stats['jobs_count']:,}`"
            )
            st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)
            confirm_clear = st.checkbox("I understand this will permanently delete all stored reviews and history.")
            if st.button("Clear Database", disabled=not confirm_clear, type="secondary"):
                db.clear_all_data()
                for k in list(st.session_state.keys()):
                    if k.startswith(("last_", "dash_summary_", "prod_sum_")):
                        del st.session_state[k]
                st.success("All stored reviews, aspects, bulk logs, and summaries were cleared.")
                st.rerun()
