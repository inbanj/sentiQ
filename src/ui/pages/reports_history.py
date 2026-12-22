"""6. Reports and History page — review archive, bulk jobs, AI summaries, and ML evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ml.model_info import NOTEBOOK_EVALUATION, get_available_eval_images
from src.ml.sentiment_model import get_sentiment_service
from src.services.analysis_service import get_database
from src.services.data_io import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from src.ui.components import render_card_header, render_empty_state, render_kpi_card, render_page_header


def render_reports_history_page() -> None:
    render_page_header(
        "Reports and History",
        "Browse persisted review history, export reports, inspect bulk upload logs, review AI summaries, and check model evaluation benchmarks.",
    )

    db = get_database()
    tab_reviews, tab_jobs, tab_summaries, tab_eval = st.tabs(
        ["Review History", "Bulk Jobs", "Saved AI Summaries", "Model Evaluation"]
    )

    with tab_reviews:
        products = db.list_products()
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.3, 1.1, 1.6])
            with f1:
                prod_filter = st.selectbox("Product", ["All Products"] + products, key="hist_prod")
            with f2:
                sent_filter = st.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"], key="hist_sent")
            with f3:
                search_q = st.text_input("Search", placeholder="Search review text or product...", key="hist_search")

        rows = db.get_reviews(
            product_name=None if prod_filter == "All Products" else prod_filter,
            sentiment=None if sent_filter == "All" else sent_filter,
            search=search_q,
            limit=500,
        )

        if not rows:
            render_empty_state(
                "No matching reviews found",
                "Try adjusting your filters or analyze reviews first to populate history.",
            )
        else:
            df = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Date": str(r["created_at"])[:16],
                        "Product": r["product_name"],
                        "Sentiment": r["sentiment"],
                        "Confidence (%)": round(float(r["confidence"]) * 100, 1),
                        "Score": round(float(r["sentiment_score"]), 3),
                        "Source": r["source"],
                        "Review": r["review_text"],
                    }
                    for r in rows
                ]
            )
            with st.container(border=True):
                st.caption(f"Showing **{len(df):,}** stored review(s)")
                st.dataframe(df, width="stretch", hide_index=True, height=360)

                e1, e2, e3, _ = st.columns([1.1, 1.1, 1.6, 1.2])
                with e1:
                    st.download_button(
                        "Export CSV",
                        data=dataframe_to_csv_bytes(df),
                        file_name="review_history.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                with e2:
                    st.download_button(
                        "Export Excel",
                        data=dataframe_to_excel_bytes(df),
                        file_name="review_history.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        width="stretch",
                    )
                with e3:
                    del_id = st.number_input("Delete review by ID", min_value=0, value=0, step=1, label_visibility="collapsed")
                if del_id > 0:
                    if st.button(f"Confirm Delete ID {int(del_id)}", type="secondary"):
                        db.delete_review(int(del_id))
                        st.success(f"Deleted review ID {int(del_id)}.")
                        st.rerun()

    with tab_jobs:
        jobs = db.get_bulk_jobs()
        if not jobs:
            render_empty_state(
                "No bulk uploads yet",
                "Uploaded CSV and Excel batch analysis runs will be logged here.",
            )
        else:
            jdf = pd.DataFrame(
                [
                    {
                        "Date": str(j["created_at"])[:16],
                        "File": j["filename"],
                        "Product": j["product_name"],
                        "Rows": j["row_count"],
                        "Valid": j["valid_count"],
                        "Positive": j["positive_count"],
                        "Neutral": j["neutral_count"],
                        "Negative": j["negative_count"],
                    }
                    for j in jobs
                ]
            )
            with st.container(border=True):
                st.dataframe(jdf, width="stretch", hide_index=True)

    with tab_summaries:
        summaries = db.get_ai_summaries()
        if not summaries:
            render_empty_state(
                "No AI summaries saved yet",
                "Generate an executive summary from the Dashboard to archive it here.",
            )
        else:
            for s in summaries:
                with st.container(border=True):
                    badge_cls = "badge-indigo" if s["provider"] == "groq" else "badge-slate"
                    provider_lbl = "Groq LLM" if s["provider"] == "groq" else "Local Fallback"
                    st.markdown(
                        f"<strong>{s['product_name']}</strong> · "
                        f"<span class='badge {badge_cls}'>{provider_lbl}</span> "
                        f"<span style='font-size:0.78rem;color:#64748B;'>{s['review_count']} reviews · {str(s['created_at'])[:16]}</span>",
                        unsafe_allow_html=True,
                    )
                    st.write(s["summary_text"])
                    if s["recommendations"]:
                        st.caption("Insights: " + " | ".join(s["recommendations"]))

    with tab_eval:
        st.caption(
            "These metrics reflect the preserved model's offline benchmark evaluation documented in "
            "`sentiment_analysis_system.ipynb` and `README.md` (not live user review counts)."
        )
        meta = get_sentiment_service().get_model_metadata()
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Active Model", meta["model_type"], f"{meta['model_size_kb']} KB")
        with m2:
            render_kpi_card("TF-IDF Vocab", f"{meta['vocab_size']:,}", f"ngrams {meta['ngram_range']}")
        with m3:
            render_kpi_card("Training Samples", f"{NOTEBOOK_EVALUATION['dataset_total']:,}", "3 balanced classes")
        with m4:
            render_kpi_card(
                "External Val. Accuracy",
                f"{NOTEBOOK_EVALUATION['external_validation_accuracy'] * 100:.2f}%",
                "Macro F1: 0.84",
            )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                render_card_header("Model Comparison (Notebook Benchmark)")
                st.dataframe(pd.DataFrame(NOTEBOOK_EVALUATION["model_comparison"]), width="stretch", hide_index=True)
        with c2:
            with st.container(border=True):
                render_card_header("Logistic Regression Per-Class Metrics")
                st.dataframe(pd.DataFrame(NOTEBOOK_EVALUATION["per_class_metrics"]), width="stretch", hide_index=True)

        images = get_available_eval_images()
        if images:
            st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
            img_cols = st.columns(2, gap="medium")
            for idx, (title, path) in enumerate(images):
                with img_cols[idx % 2]:
                    with st.container(border=True):
                        render_card_header(title)
                        st.image(str(path), width="stretch")
