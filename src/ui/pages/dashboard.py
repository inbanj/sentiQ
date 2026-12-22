"""1. Home Dashboard page — 100% real data from SQLite."""

from __future__ import annotations

import streamlit as st

from src.services.analysis_service import get_dashboard_snapshot, get_database
from src.services.llm_service import generate_review_summary
from src.ui.charts import (
    make_sentiment_donut,
    make_topics_bar_chart,
    make_trend_line_chart,
)
from src.ui.components import (
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_review_feed_item,
)
from src.ui.styles import COLORS


def render_dashboard_page() -> None:
    render_page_header(
        "Dashboard",
        "Real-time overview of customer review sentiment, trends, and top discussion topics.",
    )

    db = get_database()
    products = db.list_products()
    filter_col, _ = st.columns([1.4, 3.6])
    with filter_col:
        selected_product = st.selectbox(
            "Filter by product",
            options=["All Products"] + products,
            index=0,
            key="dashboard_product_filter",
        )

    product_filter = None if selected_product == "All Products" else selected_product
    snapshot = get_dashboard_snapshot(product_name=product_filter)
    ov = snapshot["overview"]

    if ov["total"] == 0:
        render_empty_state(
            "No reviews analyzed yet",
            "Run your first analysis in Analyze Review, Aspect Analysis, or Bulk Analysis. "
            "Every KPI, chart, and topic on this dashboard is computed live from your stored reviews.",
        )
        return

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Reviews",
            f"{ov['total']:,}",
            f"Avg confidence {ov['avg_confidence']:.1f}%",
        )
    with c2:
        render_kpi_card(
            "Positive Reviews",
            f"{ov['positive_pct']:.1f}%",
            f"{ov['positive']:,} review{'s' if ov['positive'] != 1 else ''}",
            accent_color=COLORS["positive"],
        )
    with c3:
        render_kpi_card(
            "Negative Reviews",
            f"{ov['negative_pct']:.1f}%",
            f"{ov['negative']:,} review{'s' if ov['negative'] != 1 else ''}",
            accent_color=COLORS["negative"],
        )
    with c4:
        render_kpi_card(
            "Neutral Reviews",
            f"{ov['neutral_pct']:.1f}%",
            f"{ov['neutral']:,} review{'s' if ov['neutral'] != 1 else ''}",
            accent_color=COLORS["neutral"],
        )
    with c5:
        score = ov["overall_score"]
        score_color = (
            COLORS["positive"] if score > 0.1 else COLORS["negative"] if score < -0.1 else COLORS["neutral_slate"]
        )
        render_kpi_card(
            "Sentiment Score",
            f"{score:+.2f}",
            f"Index: {ov['index_score']:.1f}/100 (vs {ov['positive_pct']:.1f}% pos)",
            accent_color=score_color,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Row 2: Donut + Trend Line
    left, right = st.columns([1.1, 1.9], gap="medium")
    with left:
        with st.container(border=True):
            render_card_header(
                "Sentiment Distribution",
                "Proportion of analyzed reviews by predicted class.",
            )
            st.plotly_chart(
                make_sentiment_donut(ov["positive"], ov["neutral"], ov["negative"]),
                width="stretch",
                config={"displayModeBar": False},
            )

    with right:
        with st.container(border=True):
            render_card_header(
                "Sentiment Trend",
                "Daily volume of Positive, Neutral, and Negative reviews.",
            )
            trend_df = snapshot["trend_df"]
            if len(trend_df) >= 1:
                st.plotly_chart(
                    make_trend_line_chart(trend_df),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("Trend data will appear once reviews are analyzed.")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Row 3: Topics + Latest Reviews
    t_col, r_col = st.columns([1.15, 1.85], gap="medium")
    with t_col:
        with st.container(border=True):
            render_card_header(
                "Most Discussed Topics",
                "Top recurring terms across analyzed review text.",
            )
            topics = snapshot["topics"]
            if topics:
                st.plotly_chart(
                    make_topics_bar_chart(topics),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("Not enough meaningful vocabulary yet to rank topics.")

    with r_col:
        with st.container(border=True):
            render_card_header(
                "Latest Analyzed Reviews",
                "Most recently processed feedback persisted in SQLite.",
            )
            for item in snapshot["latest_reviews"]:
                render_review_feed_item(
                    product=item["product_name"],
                    sentiment=item["sentiment"],
                    confidence=float(item["confidence"]),
                    review_text=item["review_text"],
                    timestamp=item["created_at"],
                )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Row 4: On-demand AI Review Summary card
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 1])
        with hdr_l:
            render_card_header(
                "AI Executive Summary",
                f"Generate a grounded summary for {selected_product} using Groq API (with automatic local fallback).",
            )
        with hdr_r:
            run_summary = st.button("Generate Summary", type="primary", width="stretch", key="dash_gen_sum")

        summary_key = f"dash_summary_{selected_product}"
        if run_summary:
            with st.spinner("Synthesizing customer feedback..."):
                reviews = snapshot["reviews"]
                res = generate_review_summary(
                    product_name=selected_product,
                    overview=ov,
                    aspect_summary=snapshot["aspect_summary"],
                    sample_positive=[r["review_text"] for r in reviews if r["sentiment"] == "Positive"],
                    sample_negative=[r["review_text"] for r in reviews if r["sentiment"] == "Negative"],
                    sample_neutral=[r["review_text"] for r in reviews if r["sentiment"] == "Neutral"],
                )
                db.save_ai_summary(
                    product_name=selected_product,
                    summary_text=res.summary_text,
                    positive_highlights=res.positive_highlights,
                    complaints=res.complaints,
                    recommendations=res.recommendations,
                    provider=res.provider,
                    model_name=res.model_name,
                    review_count=ov["total"],
                )
                st.session_state[summary_key] = res

        cached = st.session_state.get(summary_key)
        if cached:
            if cached.warning:
                st.info(cached.warning)
            provider_label = "Groq LLM" if cached.provider == "groq" else "Local Extractive Summary"
            st.markdown(
                f"<span class='badge badge-indigo'>{provider_label} · {cached.model_name}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"<p style='margin-top:0.65rem;font-size:0.93rem;line-height:1.55;'>{cached.summary_text}</p>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown("**Positive Highlights**")
                for b in cached.positive_highlights or ["None identified yet."]:
                    st.markdown(f"- {b}")
            with s2:
                st.markdown("**Common Complaints**")
                for b in cached.complaints or ["None identified yet."]:
                    st.markdown(f"- {b}")
            with s3:
                st.markdown("**Actionable Insights**")
                for b in cached.recommendations or ["None identified yet."]:
                    st.markdown(f"- {b}")
