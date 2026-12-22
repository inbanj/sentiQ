"""2. Analyze Review page — single and multi-comment analysis with explanations and ABSA."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ml.aspect_analyzer import get_aspect_service
from src.services.analysis_service import (
    analyze_multiple_reviews,
    analyze_single_review,
    get_database,
)
from src.services.llm_service import validate_prediction_with_groq
from src.ui.charts import make_probability_bar, make_token_contribution_chart
from src.ui.components import (
    aspect_chips_html,
    render_card_header,
    render_page_header,
    sentiment_badge_html,
)
from src.ui.styles import COLORS


def render_analyze_review_page() -> None:
    render_page_header(
        "Analyze Review",
        "Predict sentiment using the trained TF-IDF + Logistic Regression model, inspect confidence and feature explanations, and extract product aspects.",
    )

    existing_products = get_database().list_products()
    aspect_status = get_aspect_service().get_backend_status()

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
        with c1:
            product_input = st.text_input(
                "Product or service name",
                value="",
                placeholder="e.g., Samsung Galaxy S24",
                help="Reviews are grouped under this product for dashboard, comparison, and reporting.",
            )
        with c2:
            pick_existing = st.selectbox(
                "Or select existing product",
                options=["—"] + existing_products,
                index=0,
            )
        with c3:
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            enable_aspects = st.checkbox("Extract aspects (ABSA)", value=True)
            save_history = st.checkbox("Save to history", value=True)

        product_name = (
            product_input.strip()
            if product_input.strip()
            else (pick_existing if pick_existing != "—" else "General")
        )

    st.caption(f"Aspect classifier backend: **{aspect_status['active_backend']}**")

    tab_single, tab_multi = st.tabs(["Single Comment", "Multiple Comments"])

    with tab_single:
        with st.container(border=True):
            render_card_header(
                "Single Review Analysis",
                "Enter a customer review or social-media message to classify sentiment and inspect model reasoning.",
            )
            single_text = st.text_area(
                "Review text",
                height=120,
                placeholder="Example: The camera performs well, but charging is slow.",
                label_visibility="collapsed",
                key="single_review_input",
            )
            btn_col, _ = st.columns([1.2, 3.8])
            with btn_col:
                analyze_btn = st.button("Analyze Sentiment", type="primary", width="stretch", key="btn_single")

        if analyze_btn:
            if not single_text.strip():
                st.warning("Please enter some text before analyzing.")
            else:
                with st.spinner("Running sentiment prediction and aspect extraction..."):
                    res = analyze_single_review(
                        single_text,
                        product_name=product_name,
                        extract_aspects=enable_aspects,
                        persist=save_history,
                    )
                st.session_state["last_single_result"] = res

        res = st.session_state.get("last_single_result")
        if res:
            if not res["valid"]:
                st.warning(res["message"])
            else:
                pred = res["prediction"]
                aspects = res["aspects"]

                left, right = st.columns([1.15, 1.35], gap="medium")
                with left:
                    with st.container(border=True):
                        render_card_header("Prediction Result", f"Product: {res['product_name']}")
                        color = (
                            COLORS["positive"]
                            if pred.sentiment == "Positive"
                            else COLORS["negative"]
                            if pred.sentiment == "Negative"
                            else COLORS["neutral"]
                        )
                        st.markdown(
                            f"<div style='display:flex;align-items:center;gap:0.75rem;margin:0.35rem 0 0.75rem 0;'>"
                            f"<span style='font-size:1.65rem;font-weight:700;color:{color};'>{pred.sentiment}</span>"
                            f"{sentiment_badge_html(pred.sentiment, f'{pred.confidence * 100:.1f}% confidence')}"
                            f"<span class='badge badge-slate'>Score {pred.sentiment_score:+.2f}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.plotly_chart(
                            make_probability_bar(pred.probabilities),
                            width="stretch",
                            config={"displayModeBar": False},
                        )
                        st.caption(f"Cleaned tokens fed to TF-IDF model: `{pred.cleaned_text}`")

                with right:
                    with st.container(border=True):
                        render_card_header(
                            "Why the Model Predicted This",
                            "Exact linear feature weights (TF-IDF × Logistic Regression coefficient).",
                        )
                        if pred.top_contributors:
                            st.plotly_chart(
                                make_token_contribution_chart(pred.top_contributors),
                                width="stretch",
                                config={"displayModeBar": False},
                            )
                        else:
                            st.caption("No vocabulary features overlapped with the TF-IDF model vocabulary.")

                if enable_aspects:
                    with st.container(border=True):
                        render_card_header(
                            "Extracted Aspects",
                            "Open-domain aspect detection with per-clause sentiment classification.",
                        )
                        chip_data = [(a.aspect, a.sentiment, a.confidence) for a in aspects]
                        st.markdown(aspect_chips_html(chip_data), unsafe_allow_html=True)
                        if aspects:
                            rows = [
                                {
                                    "Aspect": a.aspect,
                                    "Mention": a.raw_mention,
                                    "Sentiment": a.sentiment,
                                    "Confidence (%)": round(a.confidence * 100, 1),
                                    "Associated Clause": a.clause,
                                    "Backend": a.backend,
                                }
                                for a in aspects
                            ]
                            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                # Optional qualitative LLM validation (preserving notebook capability)
                with st.expander("Qualitative LLM Check (Groq API)"):
                    st.caption("Optionally ask the Groq LLM to sanity-check this ML prediction (requires GROQ_API_KEY).")
                    if st.button("Validate Prediction with Groq", key="btn_groq_val"):
                        with st.spinner("Checking with Groq LLM..."):
                            ok, msg = validate_prediction_with_groq(pred.raw_text, pred.sentiment)
                        if ok:
                            st.markdown(msg)
                        else:
                            st.info(msg)

    with tab_multi:
        with st.container(border=True):
            render_card_header(
                "Multiple Comments Analysis",
                "Paste one review per line to analyze sentiment and aspects in a single batch.",
            )
            multi_text = st.text_area(
                "Comments (one per line)",
                height=160,
                placeholder=(
                    "Camera quality is excellent.\n"
                    "Battery backup is terrible.\n"
                    "Display is beautiful.\n"
                    "The camera performs well, but charging is slow."
                ),
                label_visibility="collapsed",
                key="multi_review_input",
            )
            mb_col, _ = st.columns([1.4, 3.6])
            with mb_col:
                multi_btn = st.button("Analyze All Comments", type="primary", width="stretch", key="btn_multi")

        if multi_btn:
            lines = [ln.strip() for ln in multi_text.splitlines() if ln.strip()]
            if not lines:
                st.warning("Please paste at least one comment (one per line).")
            else:
                with st.spinner(f"Analyzing {len(lines)} comments..."):
                    mres = analyze_multiple_reviews(
                        lines,
                        product_name=product_name,
                        extract_aspects=enable_aspects,
                        persist=save_history,
                        source="multi",
                    )
                st.session_state["last_multi_result"] = mres

        mres = st.session_state.get("last_multi_result")
        if mres:
            if not mres["valid"]:
                st.warning(mres["message"])
            else:
                st.success(
                    f"Analyzed **{mres['valid_count']}** comment(s) for **{mres['product_name']}**"
                    + (f" ({mres['skipped_count']} skipped — no usable words)." if mres["skipped_count"] else ".")
                )
                rows = []
                for item in mres["results"]:
                    p = item["prediction"]
                    asps = "; ".join(f"{a.aspect}: {a.sentiment}" for a in item["aspects"])
                    rows.append(
                        {
                            "Comment": p.raw_text,
                            "Sentiment": p.sentiment if p.valid else "Invalid",
                            "Confidence (%)": round(p.confidence * 100, 1) if p.valid else 0.0,
                            "Score": round(p.sentiment_score, 2) if p.valid else 0.0,
                            "Extracted Aspects": asps or "—",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
