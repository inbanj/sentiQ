"""4. Aspect Analysis & Overall Product Sentiment page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ml.aspect_analyzer import get_aspect_service
from src.ml.preprocessing import extract_top_topics
from src.services.analysis_service import (
    aggregate_aspect_metrics,
    analyze_multiple_reviews,
    compute_overview_metrics,
    get_database,
)
from src.services.llm_service import generate_review_summary
from src.ui.charts import make_aspect_stacked_bar, make_sentiment_donut, make_topics_bar_chart
from src.ui.components import (
    aspect_chips_html,
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    sentiment_badge_html,
)
from src.ui.styles import COLORS


def render_aspect_analysis_page() -> None:
    render_page_header(
        "Aspect Analysis",
        "Automatically extract product aspects, classify opinions per clause, and review overall product-level sentiment.",
    )

    aspect_status = get_aspect_service().get_backend_status()
    db = get_database()

    tab_analyze, tab_product = st.tabs(["Analyze Product Comments", "Stored Product Insights"])

    with tab_analyze:
        with st.container(border=True):
            render_card_header(
                "Aspect-Based Sentiment Extraction",
                f"Active NLP backend: {aspect_status['active_backend']} · POS tagger: "
                f"{'enabled' if aspect_status['pos_tagger_available'] else 'structural fallback'}",
            )
            if aspect_status.get("note"):
                st.info(aspect_status["note"])

            p_col, s_col = st.columns([2.4, 1.0])
            with p_col:
                product_name = st.text_input(
                    "Product / Service Name",
                    placeholder="e.g., Samsung Galaxy S24",
                    key="absa_product_name",
                )
            with s_col:
                st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
                persist_absa = st.checkbox("Save to product history", value=True, key="absa_persist")

            comments_raw = st.text_area(
                "Customer comments (one per line)",
                height=165,
                placeholder=(
                    "Camera quality is excellent.\n"
                    "Battery backup is terrible.\n"
                    "Display is beautiful.\n"
                    "The camera performs well, but charging is slow."
                ),
                key="absa_comments_input",
            )
            ab1, _ = st.columns([1.4, 3.6])
            with ab1:
                run_absa = st.button("Extract Aspects", type="primary", width="stretch", key="btn_absa")

        if run_absa:
            comments = [ln.strip() for ln in comments_raw.splitlines() if ln.strip()]
            if not comments:
                st.warning("Please enter at least one customer comment.")
            else:
                prod = product_name.strip() or "Unnamed Product"
                with st.spinner("Extracting product aspects and classifying clause sentiments..."):
                    out = analyze_multiple_reviews(
                        comments,
                        product_name=prod,
                        extract_aspects=True,
                        persist=persist_absa,
                        source="aspect_analysis",
                    )
                st.session_state["last_absa_run"] = out

        out = st.session_state.get("last_absa_run")
        if out and out.get("valid"):
            prod = out["product_name"]
            all_aspect_rows: list[dict] = []
            review_rows: list[dict] = []
            for item in out["results"]:
                p = item["prediction"]
                if not p.valid:
                    continue
                review_rows.append(
                    {
                        "sentiment": p.sentiment,
                        "confidence": p.confidence,
                        "sentiment_score": p.sentiment_score,
                        "review_text": p.raw_text,
                    }
                )
                for a in item["aspects"]:
                    all_aspect_rows.append(
                        {
                            "aspect": a.aspect,
                            "raw_mention": a.raw_mention,
                            "clause": a.clause,
                            "sentiment": a.sentiment,
                            "confidence": a.confidence,
                            "backend": a.backend,
                        }
                    )

            ov = compute_overview_metrics(review_rows)
            agg = aggregate_aspect_metrics(all_aspect_rows)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Product", prod, f"{ov['total']} comments analyzed")
            with k2:
                render_kpi_card(
                    "Positive Reviews %",
                    f"{ov['positive_pct']:.1f}%",
                    f"{ov['positive']} of {ov['total']} reviews",
                    accent_color=COLORS["positive"],
                )
            with k3:
                render_kpi_card(
                    "Overall Sentiment Score",
                    f"{ov['overall_score']:+.2f}",
                    f"Index: {ov['index_score']:.1f}/100 (polarity scale -1 to +1)",
                    accent_color=COLORS["primary"],
                )
            with k4:
                render_kpi_card(
                    "Unique Aspects Found",
                    f"{len(agg)}",
                    f"{len(all_aspect_rows)} total mentions",
                )

            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

            if agg:
                left, right = st.columns([1.35, 1.15], gap="medium")
                with left:
                    with st.container(border=True):
                        render_card_header(
                            "Aspect Sentiment Distribution",
                            "Stacked count of Positive, Neutral, and Negative mentions per aspect.",
                        )
                        st.plotly_chart(
                            make_aspect_stacked_bar(agg),
                            width="stretch",
                            config={"displayModeBar": False},
                        )

                with right:
                    with st.container(border=True):
                        render_card_header("Aspect Summary", "Most appreciated and criticized product dimensions.")
                        chips = [(a["aspect"], a["dominant"], None) for a in agg]
                        st.markdown(aspect_chips_html(chips), unsafe_allow_html=True)
                        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                        table_df = pd.DataFrame(
                            [
                                {
                                    "Aspect": a["aspect"],
                                    "Sentiment": a["dominant"],
                                    "Mentions": a["mentions"],
                                    "Pos": a["positive"],
                                    "Neu": a["neutral"],
                                    "Neg": a["negative"],
                                    "Net Score": f"{a['net_score']:+.2f}",
                                }
                                for a in agg
                            ]
                        )
                        st.dataframe(table_df, width="stretch", hide_index=True)

                with st.container(border=True):
                    render_card_header(
                        "Per-Sentence Aspect Associations",
                        "Each extracted opinion is tied strictly to its own clause — never unrelated comments.",
                    )
                    detail_df = pd.DataFrame(
                        [
                            {
                                "Aspect": r["aspect"],
                                "Raw Mention": r["raw_mention"],
                                "Sentiment": r["sentiment"],
                                "Confidence (%)": round(r["confidence"] * 100, 1),
                                "Associated Clause": r["clause"],
                            }
                            for r in all_aspect_rows
                        ]
                    )
                    st.dataframe(detail_df, width="stretch", hide_index=True)
            else:
                render_empty_state(
                    "No product aspects detected",
                    "Try comments that mention specific features or attributes (e.g., 'Camera quality is excellent' or 'Charging is slow').",
                )

    with tab_product:
        products = db.list_products()
        if not products:
            render_empty_state(
                "No stored products yet",
                "Analyze comments with 'Save to history' enabled or upload a dataset in Bulk Analysis to explore product-level intelligence.",
            )
            return

        selected = st.selectbox("Select product to inspect", options=products, key="stored_absa_prod")
        reviews = db.get_reviews(product_name=selected)
        aspects = db.get_aspects(product_name=selected)
        ov = compute_overview_metrics(reviews)
        agg = aggregate_aspect_metrics(aspects)
        topics = extract_top_topics([r["review_text"] for r in reviews], top_n=10)

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card("Reviews Analyzed", f"{ov['total']:,}")
        with p2:
            render_kpi_card(
                "Positive Review %",
                f"{ov['positive_pct']:.1f}%",
                "Share of reviews labeled Positive",
                accent_color=COLORS["positive"],
            )
        with p3:
            render_kpi_card(
                "Product Sentiment Score",
                f"{ov['overall_score']:+.2f}",
                f"Weighted polarity index: {ov['index_score']:.1f}/100",
                accent_color=COLORS["primary"],
            )
        with p4:
            render_kpi_card("Aspect Mentions", f"{len(aspects):,}", f"{len(agg)} unique aspects")

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        c_left, c_right = st.columns([1.0, 1.5], gap="medium")
        with c_left:
            with st.container(border=True):
                render_card_header("Overall Sentiment Distribution", f"Reviews for {selected}")
                st.plotly_chart(
                    make_sentiment_donut(ov["positive"], ov["neutral"], ov["negative"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with c_right:
            with st.container(border=True):
                render_card_header("Aspect Sentiment Breakdown", "Computed solely from clauses mentioning each aspect.")
                if agg:
                    st.plotly_chart(
                        make_aspect_stacked_bar(agg),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                else:
                    st.caption("No aspect mentions recorded for this product yet.")

        appreciated = [a for a in agg if a["net_score"] > 0]
        appreciated.sort(key=lambda x: (x["net_score"], x["mentions"]), reverse=True)
        criticized = [a for a in agg if a["net_score"] < 0]
        criticized.sort(key=lambda x: (x["net_score"], -x["mentions"]))

        a1, a2, a3 = st.columns(3, gap="medium")
        with a1:
            with st.container(border=True):
                render_card_header("Most Appreciated Aspects")
                if appreciated:
                    for item in appreciated[:5]:
                        st.markdown(
                            f"{sentiment_badge_html('Positive', item['aspect'])} "
                            f"<span style='font-size:0.8rem;color:#64748B;'>{item['positive']}/{item['mentions']} pos · {item['net_score']:+.2f}</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No net-positive aspects yet.")
        with a2:
            with st.container(border=True):
                render_card_header("Most Criticized Aspects")
                if criticized:
                    for item in criticized[:5]:
                        st.markdown(
                            f"{sentiment_badge_html('Negative', item['aspect'])} "
                            f"<span style='font-size:0.8rem;color:#64748B;'>{item['negative']}/{item['mentions']} neg · {item['net_score']:+.2f}</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No net-negative aspects yet.")
        with a3:
            with st.container(border=True):
                render_card_header("Frequently Discussed Topics")
                if topics:
                    st.plotly_chart(
                        make_topics_bar_chart(topics[:6]),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                else:
                    st.caption("Not enough review text yet.")

        with st.container(border=True):
            h1, h2 = st.columns([3, 1])
            with h1:
                render_card_header("Customer Opinion Summary", f"Grounded summary for {selected}.")
            with h2:
                gen = st.button("Summarize Opinions", type="primary", width="stretch", key="prod_sum_btn")
            if gen:
                with st.spinner("Generating summary..."):
                    sum_res = generate_review_summary(
                        product_name=selected,
                        overview=ov,
                        aspect_summary=agg,
                        sample_positive=[r["review_text"] for r in reviews if r["sentiment"] == "Positive"],
                        sample_negative=[r["review_text"] for r in reviews if r["sentiment"] == "Negative"],
                        sample_neutral=[r["review_text"] for r in reviews if r["sentiment"] == "Neutral"],
                    )
                    st.session_state[f"prod_sum_{selected}"] = sum_res
            cached = st.session_state.get(f"prod_sum_{selected}")
            if cached:
                if cached.warning:
                    st.info(cached.warning)
                st.write(cached.summary_text)
