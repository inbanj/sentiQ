"""5. Product Comparison page — side-by-side comparison strictly from stored reviews."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.services.analysis_service import compare_products, get_database
from src.ui.charts import make_comparison_aspect_chart, make_comparison_overall_chart
from src.ui.components import (
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)
from src.ui.styles import COLORS


def render_comparison_page() -> None:
    render_page_header(
        "Product Comparison",
        "Compare two products side by side using only their stored customer reviews and extracted aspects.",
    )

    products = get_database().list_products()
    if len(products) < 2:
        render_empty_state(
            "At least two products are required",
            "Analyze or upload reviews for at least two distinct product names (for example, 'Samsung Galaxy S24' and 'iPhone 16') to unlock side-by-side comparison.",
        )
        return

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            prod_a = st.selectbox("Product A", options=products, index=0, key="cmp_prod_a")
        with c2:
            default_b = 1 if len(products) > 1 else 0
            prod_b = st.selectbox("Product B", options=products, index=default_b, key="cmp_prod_b")

    if prod_a == prod_b:
        st.warning("Please select two different products to compare.")
        return

    data = compare_products(prod_a, prod_b)
    ov_a = data["overview_a"]
    ov_b = data["overview_b"]

    if not data["sufficient_a"] or not data["sufficient_b"]:
        st.warning("One or both selected products have insufficient stored review data.")
        return

    # Overall comparison KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            f"{prod_a} Score",
            f"{ov_a['overall_score']:+.2f}",
            f"{ov_a['total']} reviews · {ov_a['positive_pct']:.1f}% pos",
            accent_color=COLORS["primary"],
        )
    with k2:
        render_kpi_card(
            f"{prod_b} Score",
            f"{ov_b['overall_score']:+.2f}",
            f"{ov_b['total']} reviews · {ov_b['positive_pct']:.1f}% pos",
            accent_color="#0EA5E9",
        )
    with k3:
        diff = ov_a["overall_score"] - ov_b["overall_score"]
        leader = prod_a if diff > 0.02 else prod_b if diff < -0.02 else "Tie"
        render_kpi_card(
            "Overall Leader",
            leader,
            f"Score delta: {abs(diff):.2f}",
            accent_color=COLORS["positive"] if leader != "Tie" else COLORS["neutral_slate"],
        )
    with k4:
        shared_aspects = sum(
            1 for r in data["aspect_comparison"] if r["a_mentions"] > 0 and r["b_mentions"] > 0
        )
        render_kpi_card(
            "Shared Aspects",
            f"{shared_aspects}",
            f"{len(data['aspect_comparison'])} total aspects across both",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns([1.05, 1.35], gap="medium")
    with ch1:
        with st.container(border=True):
            render_card_header("Overall Sentiment Comparison", "Percentage distribution of reviews.")
            st.plotly_chart(
                make_comparison_overall_chart(prod_a, ov_a, prod_b, ov_b),
                width="stretch",
                config={"displayModeBar": False},
            )
    with ch2:
        with st.container(border=True):
            render_card_header("Aspect Net Score Comparison", "Net polarity score (-1 to +1) per detected aspect.")
            aspect_rows = data["aspect_comparison"]
            if aspect_rows:
                st.plotly_chart(
                    make_comparison_aspect_chart(prod_a, prod_b, aspect_rows),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("No aspect data available for comparison yet.")

    # Key aspect comparison table (highlights Camera, Battery, Display, Price if present, plus all extracted)
    with st.container(border=True):
        render_card_header(
            "Detailed Aspect Comparison Table",
            "Missing aspect entries are explicitly marked 'Insufficient data' rather than estimated.",
        )
        aspect_rows = data["aspect_comparison"]
        if aspect_rows:
            table_data = []
            for r in aspect_rows:
                table_data.append(
                    {
                        "Aspect": r["aspect"],
                        f"{prod_a} Sentiment": r["a_dominant"],
                        f"{prod_a} Pos %": f"{r['a_pos_pct']:.1f}%" if r["a_pos_pct"] is not None else "Insufficient data",
                        f"{prod_a} Mentions": r["a_mentions"],
                        f"{prod_b} Sentiment": r["b_dominant"],
                        f"{prod_b} Pos %": f"{r['b_pos_pct']:.1f}%" if r["b_pos_pct"] is not None else "Insufficient data",
                        f"{prod_b} Mentions": r["b_mentions"],
                    }
                )
            st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)
        else:
            st.info("No aspect mentions were extracted for these products yet.")

    # Most common complaints side by side
    comp_a, comp_b = st.columns(2, gap="medium")
    with comp_a:
        with st.container(border=True):
            render_card_header(f"Recent Complaints — {prod_a}")
            if data["complaints_a"]:
                for txt in data["complaints_a"]:
                    st.markdown(f"- {txt}")
            else:
                st.caption("No negative reviews recorded for this product.")
    with comp_b:
        with st.container(border=True):
            render_card_header(f"Recent Complaints — {prod_b}")
            if data["complaints_b"]:
                for txt in data["complaints_b"]:
                    st.markdown(f"- {txt}")
            else:
                st.caption("No negative reviews recorded for this product.")
