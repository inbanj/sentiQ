"""3. Bulk Review Analysis page — CSV/Excel upload, column picker, batch + ABSA, filters, export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.services.analysis_service import analyze_bulk_dataframe
from src.services.data_io import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    guess_product_column,
    guess_review_column,
    load_tabular_file,
)
from src.ui.charts import make_sentiment_donut
from src.ui.components import (
    render_card_header,
    render_kpi_card,
    render_page_header,
)
from src.ui.styles import COLORS


def render_bulk_analysis_page() -> None:
    render_page_header(
        "Bulk Analysis",
        "Upload CSV or Excel customer review datasets for batch sentiment prediction, aspect extraction, filtering, and export.",
    )

    with st.container(border=True):
        render_card_header(
            "Upload Dataset",
            "Supports .csv, .xlsx, and .xls files. Missing values and invalid rows are handled automatically.",
        )
        uploaded = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            label_visibility="collapsed",
        )

    if uploaded is None:
        st.info("Upload a CSV or Excel file with a text/review column to begin batch analysis.")
        return

    try:
        df = load_tabular_file(uploaded, filename=uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.success(f"Loaded **{uploaded.name}** — **{len(df):,}** rows × **{len(df.columns)}** columns.")

    with st.container(border=True):
        render_card_header("Configure Analysis", "Select the text column and optional product column.")
        cols = list(df.columns)
        guessed_review = guess_review_column(cols)
        guessed_product = guess_product_column(cols)

        c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
        with c1:
            review_col = st.selectbox(
                "Review text column",
                options=cols,
                index=cols.index(guessed_review) if guessed_review in cols else 0,
            )
        with c2:
            prod_options = ["(Use single product name below)"] + cols
            default_prod_idx = prod_options.index(guessed_product) if guessed_product in prod_options else 0
            selected_prod_col = st.selectbox("Product column (optional)", options=prod_options, index=default_prod_idx)
        with c3:
            default_product = st.text_input(
                "Default product name",
                value=uploaded.name.rsplit(".", 1)[0].replace("_", " ").strip() or "General",
            )

        missing_count = int(df[review_col].isna().sum() + (df[review_col].fillna("").astype(str).str.strip() == "").sum())
        if missing_count > 0:
            st.warning(f"Detected **{missing_count}** empty/missing cell(s) in `{review_col}`. These will be safely flagged and skipped.")

        opt1, opt2, opt3 = st.columns([1.3, 1.3, 1.4])
        with opt1:
            extract_aspects = st.checkbox("Extract aspects per review (ABSA)", value=True, key="bulk_absa")
        with opt2:
            save_to_db = st.checkbox("Save results to SQLite history", value=True, key="bulk_save")
        with opt3:
            run_btn = st.button("Run Bulk Analysis", type="primary", width="stretch", key="btn_bulk_run")

        with st.expander("Preview uploaded data (first 5 rows)"):
            st.dataframe(df.head(5), width="stretch")

    if run_btn:
        progress = st.progress(0.0, text="Running batch sentiment prediction...")
        product_col = None if selected_prod_col.startswith("(") else selected_prod_col

        def _update(pct: float) -> None:
            progress.progress(min(max(pct, 0.0), 1.0), text=f"Analyzing reviews... {pct * 100:.0f}%")

        try:
            bulk_res = analyze_bulk_dataframe(
                df,
                review_column=review_col,
                filename=uploaded.name,
                default_product=default_product,
                product_column=product_col,
                extract_aspects=extract_aspects,
                persist=save_to_db,
                progress_callback=_update,
            )
            progress.empty()
            st.session_state["last_bulk_result"] = bulk_res
            st.session_state["last_bulk_filename"] = uploaded.name.rsplit(".", 1)[0]
        except Exception as exc:
            progress.empty()
            st.error(f"Bulk analysis failed: {exc}")
            return

    bulk_res = st.session_state.get("last_bulk_result")
    if not bulk_res:
        return

    res_df: pd.DataFrame = bulk_res["results_df"]
    valid_c = bulk_res["valid_count"]
    pos_c = bulk_res["positive_count"]
    neu_c = bulk_res["neutral_count"]
    neg_c = bulk_res["negative_count"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Rows Uploaded", f"{bulk_res['total_rows']:,}")
    with k2:
        render_kpi_card("Analyzed", f"{valid_c:,}", f"{bulk_res['skipped_count']} skipped")
    with k3:
        pct = (pos_c * 100.0 / valid_c) if valid_c else 0.0
        render_kpi_card("Positive", f"{pos_c:,}", f"{pct:.1f}%", accent_color=COLORS["positive"])
    with k4:
        pct = (neu_c * 100.0 / valid_c) if valid_c else 0.0
        render_kpi_card("Neutral", f"{neu_c:,}", f"{pct:.1f}%", accent_color=COLORS["neutral"])
    with k5:
        pct = (neg_c * 100.0 / valid_c) if valid_c else 0.0
        render_kpi_card("Negative", f"{neg_c:,}", f"{pct:.1f}%", accent_color=COLORS["negative"])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    chart_col, filter_col = st.columns([1.1, 2.2], gap="medium")
    with chart_col:
        with st.container(border=True):
            render_card_header("Batch Distribution", "Sentiment breakdown of valid rows.")
            if valid_c > 0:
                st.plotly_chart(
                    make_sentiment_donut(pos_c, neu_c, neg_c),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("No valid rows were predicted.")

    with filter_col:
        with st.container(border=True):
            render_card_header("Analyzed Results Table", "Filter by sentiment and download as CSV or Excel.")
            fc1, fc2 = st.columns([1.5, 1.5])
            with fc1:
                sent_filter = st.multiselect(
                    "Filter sentiments",
                    options=["Positive", "Neutral", "Negative", "Invalid"],
                    default=["Positive", "Neutral", "Negative"],
                    key="bulk_sent_filter",
                )
            with fc2:
                search_q = st.text_input("Search review text", placeholder="Filter keyword...", key="bulk_search")

            filtered = res_df[res_df["Sentiment"].isin(sent_filter)] if sent_filter else res_df.iloc[0:0]
            if search_q.strip():
                filtered = filtered[
                    filtered["Review"].str.contains(search_q.strip(), case=False, na=False)
                    | filtered["Aspects"].str.contains(search_q.strip(), case=False, na=False)
                ]

            st.caption(f"Showing **{len(filtered):,}** of **{len(res_df):,}** rows")
            st.dataframe(filtered, width="stretch", hide_index=True, height=340)

            base_name = st.session_state.get("last_bulk_filename", "analyzed_reviews")
            d1, d2, _ = st.columns([1.2, 1.2, 2.0])
            with d1:
                st.download_button(
                    "Download CSV",
                    data=dataframe_to_csv_bytes(filtered),
                    file_name=f"{base_name}_sentiment.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with d2:
                st.download_button(
                    "Download Excel",
                    data=dataframe_to_excel_bytes(filtered),
                    file_name=f"{base_name}_sentiment.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )
