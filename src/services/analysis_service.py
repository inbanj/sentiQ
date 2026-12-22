"""High-level orchestration for sentiment analysis, ABSA, bulk jobs, and product comparisons."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from typing import Iterable

import pandas as pd

from src.database import ReviewDatabase
from src.ml.aspect_analyzer import AspectSentiment, get_aspect_service
from src.ml.preprocessing import extract_top_topics
from src.ml.sentiment_model import PredictionResult, get_sentiment_service

db_singleton = ReviewDatabase()


def get_database() -> ReviewDatabase:
    return db_singleton


def _aspects_to_dicts(aspects: list[AspectSentiment]) -> list[dict]:
    return [asdict(a) for a in aspects]


def analyze_single_review(
    text: str,
    product_name: str = "General",
    *,
    extract_aspects: bool = True,
    persist: bool = True,
) -> dict:
    """Run full sentiment prediction + explanation + ABSA on a single review."""
    sentiment_svc = get_sentiment_service()
    pred = sentiment_svc.predict_single(text, include_explanation=True)
    if not pred.valid:
        return {"valid": False, "message": pred.message, "prediction": pred, "aspects": []}

    aspects: list[AspectSentiment] = []
    if extract_aspects:
        aspects = get_aspect_service().analyze_text(text, product_name=product_name)

    review_id: int | None = None
    if persist:
        review_id = get_database().save_review_with_aspects(
            product_name=product_name,
            review_text=pred.raw_text,
            cleaned_text=pred.cleaned_text,
            sentiment=pred.sentiment,
            confidence=pred.confidence,
            probabilities=pred.probabilities,
            sentiment_score=pred.sentiment_score,
            aspects=_aspects_to_dicts(aspects),
            source="single",
        )

    return {
        "valid": True,
        "message": "",
        "review_id": review_id,
        "product_name": product_name.strip() or "General",
        "prediction": pred,
        "aspects": aspects,
    }


def analyze_multiple_reviews(
    comments: Iterable[str],
    product_name: str = "General",
    *,
    extract_aspects: bool = True,
    persist: bool = True,
    source: str = "multi",
) -> dict:
    """Analyze a list of reviews in batch with optional aspect extraction and persistence."""
    cleaned_comments = [str(c).strip() for c in comments if str(c).strip()]
    if not cleaned_comments:
        return {"valid": False, "message": "Please provide at least one non-empty comment.", "results": []}

    sentiment_svc = get_sentiment_service()
    preds: list[PredictionResult] = sentiment_svc.predict_batch(cleaned_comments, include_explanations=True)
    aspect_svc = get_aspect_service() if extract_aspects else None

    items_to_save: list[dict] = []
    records: list[dict] = []
    skipped = 0

    for pred in preds:
        if not pred.valid:
            skipped += 1
            records.append(
                {
                    "valid": False,
                    "message": pred.message,
                    "product_name": product_name.strip() or "General",
                    "prediction": pred,
                    "aspects": [],
                }
            )
            continue

        aspects = aspect_svc.analyze_text(pred.raw_text, product_name=product_name) if aspect_svc else []
        aspect_dicts = _aspects_to_dicts(aspects)
        records.append(
            {
                "valid": True,
                "message": "",
                "product_name": product_name.strip() or "General",
                "prediction": pred,
                "aspects": aspects,
            }
        )
        items_to_save.append(
            {
                "product_name": product_name.strip() or "General",
                "review_text": pred.raw_text,
                "cleaned_text": pred.cleaned_text,
                "sentiment": pred.sentiment,
                "confidence": pred.confidence,
                "probabilities": pred.probabilities,
                "sentiment_score": pred.sentiment_score,
                "aspects": aspect_dicts,
                "source": source,
            }
        )

    if persist and items_to_save:
        get_database().save_reviews_bulk(items_to_save)

    return {
        "valid": len(items_to_save) > 0,
        "message": "" if items_to_save else "None of the entered comments contained usable words.",
        "results": records,
        "valid_count": len(items_to_save),
        "skipped_count": skipped,
        "product_name": product_name.strip() or "General",
    }


def analyze_bulk_dataframe(
    df: pd.DataFrame,
    review_column: str,
    *,
    filename: str = "uploaded.csv",
    default_product: str = "General",
    product_column: str | None = None,
    extract_aspects: bool = True,
    persist: bool = True,
    progress_callback=None,
) -> dict:
    """Process an uploaded CSV/Excel DataFrame with batch prediction and ABSA."""
    if review_column not in df.columns:
        raise ValueError(f"Column '{review_column}' was not found in the uploaded file.")

    working = df.copy()
    raw_texts: list[str] = []
    products: list[str] = []

    for _, row in working.iterrows():
        val = row[review_column]
        raw_texts.append("" if pd.isna(val) else str(val).strip())
        if product_column and product_column in working.columns and not pd.isna(row[product_column]):
            prod = str(row[product_column]).strip() or default_product
        else:
            prod = default_product.strip() or "General"
        products.append(prod)

    sentiment_svc = get_sentiment_service()
    preds = sentiment_svc.predict_batch(raw_texts, include_explanations=False)
    aspect_svc = get_aspect_service() if extract_aspects else None

    result_rows: list[dict] = []
    items_to_save: list[dict] = []
    pos_c = neu_c = neg_c = 0
    total = len(preds)

    for idx, (pred, prod) in enumerate(zip(preds, products)):
        if pred.valid:
            aspects = aspect_svc.analyze_text(pred.raw_text, product_name=prod) if aspect_svc else []
            aspect_dicts = _aspects_to_dicts(aspects)
            aspect_summary_str = "; ".join(f"{a.aspect}: {a.sentiment}" for a in aspects) if aspects else ""

            if pred.sentiment == "Positive":
                pos_c += 1
            elif pred.sentiment == "Negative":
                neg_c += 1
            else:
                neu_c += 1

            items_to_save.append(
                {
                    "product_name": prod,
                    "review_text": pred.raw_text,
                    "cleaned_text": pred.cleaned_text,
                    "sentiment": pred.sentiment,
                    "confidence": pred.confidence,
                    "probabilities": pred.probabilities,
                    "sentiment_score": pred.sentiment_score,
                    "aspects": aspect_dicts,
                    "source": "bulk",
                }
            )
            status = "Analyzed"
        else:
            aspects = []
            aspect_summary_str = ""
            status = f"Skipped ({pred.message})"

        result_rows.append(
            {
                "Product": prod,
                "Review": pred.raw_text,
                "Sentiment": pred.sentiment if pred.valid else "Invalid",
                "Confidence (%)": round(pred.confidence * 100, 1) if pred.valid else 0.0,
                "Sentiment Score": round(pred.sentiment_score, 3) if pred.valid else 0.0,
                "P(Positive)": round(pred.probabilities.get("Positive", 0.0), 3) if pred.valid else 0.0,
                "P(Neutral)": round(pred.probabilities.get("Neutral", 0.0), 3) if pred.valid else 0.0,
                "P(Negative)": round(pred.probabilities.get("Negative", 0.0), 3) if pred.valid else 0.0,
                "Aspects": aspect_summary_str,
                "Status": status,
            }
        )

        if progress_callback and (idx % max(1, total // 25) == 0 or idx == total - 1):
            progress_callback((idx + 1) / max(1, total))

    batch_id: int | None = None
    if persist and items_to_save:
        db = get_database()
        job_product = default_product.strip() or ("Multiple" if product_column else "General")
        batch_id = db.create_bulk_job(
            filename=filename,
            product_name=job_product,
            row_count=total,
            valid_count=len(items_to_save),
            positive_count=pos_c,
            neutral_count=neu_c,
            negative_count=neg_c,
        )
        db.save_reviews_bulk(items_to_save, batch_id=batch_id)

    results_df = pd.DataFrame(result_rows)
    return {
        "results_df": results_df,
        "total_rows": total,
        "valid_count": len(items_to_save),
        "skipped_count": total - len(items_to_save),
        "positive_count": pos_c,
        "neutral_count": neu_c,
        "negative_count": neg_c,
        "batch_id": batch_id,
    }


def compute_overview_metrics(reviews: list[dict]) -> dict:
    """Compute real KPI metrics from stored review rows.

    Clearly separates:
      - positive_pct / negative_pct / neutral_pct (share of reviews in each class)
      - overall_score (mean continuous polarity P(Pos) - P(Neg) in [-1, +1])
      - index_score (overall_score rescaled to 0..100 for executive display)
    """
    total = len(reviews)
    if total == 0:
        return {
            "total": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "positive_pct": 0.0,
            "neutral_pct": 0.0,
            "negative_pct": 0.0,
            "overall_score": 0.0,
            "index_score": 50.0,
            "avg_confidence": 0.0,
        }

    pos = sum(1 for r in reviews if r["sentiment"] == "Positive")
    neu = sum(1 for r in reviews if r["sentiment"] == "Neutral")
    neg = sum(1 for r in reviews if r["sentiment"] == "Negative")
    avg_score = sum(float(r["sentiment_score"]) for r in reviews) / total
    avg_conf = sum(float(r["confidence"]) for r in reviews) / total

    return {
        "total": total,
        "positive": pos,
        "neutral": neu,
        "negative": neg,
        "positive_pct": round(pos * 100.0 / total, 1),
        "neutral_pct": round(neu * 100.0 / total, 1),
        "negative_pct": round(neg * 100.0 / total, 1),
        "overall_score": round(avg_score, 3),
        "index_score": round((avg_score + 1.0) * 50.0, 1),
        "avg_confidence": round(avg_conf * 100.0, 1),
    }


def aggregate_aspect_metrics(aspects: list[dict]) -> list[dict]:
    """Aggregate aspect-level mention counts, percentages, and net sentiment score."""
    grouped: dict[str, dict] = defaultdict(
        lambda: {"positive": 0, "neutral": 0, "negative": 0, "mentions": 0, "conf_sum": 0.0, "samples": []}
    )
    for row in aspects:
        key = str(row["aspect"]).strip()
        if not key:
            continue
        bucket = grouped[key]
        bucket["mentions"] += 1
        bucket["conf_sum"] += float(row.get("confidence", 0.0))
        sent = row["sentiment"]
        if sent == "Positive":
            bucket["positive"] += 1
        elif sent == "Negative":
            bucket["negative"] += 1
        else:
            bucket["neutral"] += 1
        if len(bucket["samples"]) < 4:
            bucket["samples"].append({"clause": row["clause"], "sentiment": sent})

    output: list[dict] = []
    for aspect, b in grouped.items():
        m = b["mentions"]
        pos_pct = b["positive"] * 100.0 / m
        neu_pct = b["neutral"] * 100.0 / m
        neg_pct = b["negative"] * 100.0 / m
        net = (b["positive"] - b["negative"]) / m
        dominant = "Positive" if b["positive"] >= max(b["neutral"], b["negative"]) and b["positive"] > 0 else (
            "Negative" if b["negative"] >= max(b["neutral"], b["positive"]) and b["negative"] > 0 else "Neutral"
        )
        output.append(
            {
                "aspect": aspect,
                "mentions": m,
                "positive": b["positive"],
                "neutral": b["neutral"],
                "negative": b["negative"],
                "positive_pct": round(pos_pct, 1),
                "neutral_pct": round(neu_pct, 1),
                "negative_pct": round(neg_pct, 1),
                "net_score": round(net, 3),
                "avg_confidence": round((b["conf_sum"] / m) * 100.0, 1),
                "dominant": dominant,
                "samples": b["samples"],
            }
        )

    output.sort(key=lambda x: (-x["mentions"], x["aspect"]))
    return output


def build_trend_dataframe(reviews: list[dict]) -> pd.DataFrame:
    """Group reviews by date to compute sentiment trend over time."""
    if not reviews:
        return pd.DataFrame(columns=["Date", "Total", "Positive", "Neutral", "Negative", "Avg Score"])

    rows = []
    for r in reviews:
        ts = str(r["created_at"])[:10]
        rows.append(
            {
                "Date": ts,
                "Sentiment": r["sentiment"],
                "Score": float(r["sentiment_score"]),
            }
        )
    df = pd.DataFrame(rows)
    grouped = (
        df.groupby("Date")
        .agg(
            Total=("Sentiment", "count"),
            Positive=("Sentiment", lambda s: int((s == "Positive").sum())),
            Neutral=("Sentiment", lambda s: int((s == "Neutral").sum())),
            Negative=("Sentiment", lambda s: int((s == "Negative").sum())),
            Avg_Score=("Score", "mean"),
        )
        .reset_index()
        .sort_values("Date")
    )
    grouped["Avg Score"] = grouped["Avg_Score"].round(3)
    return grouped.drop(columns=["Avg_Score"])


def get_dashboard_snapshot(product_name: str | None = None) -> dict:
    """Collect all real SQLite analytics needed to render the Home Dashboard."""
    db = get_database()
    reviews = db.get_reviews(product_name=product_name)
    aspects = db.get_aspects(product_name=product_name)

    overview = compute_overview_metrics(reviews)
    aspect_summary = aggregate_aspect_metrics(aspects)
    trend_df = build_trend_dataframe(reviews)
    topics = extract_top_topics([r["review_text"] for r in reviews], top_n=10)

    return {
        "reviews": reviews,
        "overview": overview,
        "aspect_summary": aspect_summary,
        "trend_df": trend_df,
        "topics": topics,
        "latest_reviews": reviews[:8],
    }


def compare_products(product_a: str, product_b: str) -> dict:
    """Compare two products strictly using their stored review and aspect data."""
    db = get_database()
    reviews_a = db.get_reviews(product_name=product_a)
    reviews_b = db.get_reviews(product_name=product_b)
    aspects_a = db.get_aspects(product_name=product_a)
    aspects_b = db.get_aspects(product_name=product_b)

    ov_a = compute_overview_metrics(reviews_a)
    ov_b = compute_overview_metrics(reviews_b)
    asp_a = {item["aspect"].lower(): item for item in aggregate_aspect_metrics(aspects_a)}
    asp_b = {item["aspect"].lower(): item for item in aggregate_aspect_metrics(aspects_b)}

    all_keys = sorted(
        set(asp_a.keys()) | set(asp_b.keys()),
        key=lambda k: -((asp_a[k]["mentions"] if k in asp_a else 0) + (asp_b[k]["mentions"] if k in asp_b else 0)),
    )

    aspect_comparison: list[dict] = []
    for k in all_keys:
        a_item = asp_a.get(k)
        b_item = asp_b.get(k)
        display_name = (a_item or b_item)["aspect"]  # type: ignore[index]
        aspect_comparison.append(
            {
                "aspect": display_name,
                "a_mentions": a_item["mentions"] if a_item else 0,
                "b_mentions": b_item["mentions"] if b_item else 0,
                "a_pos_pct": a_item["positive_pct"] if a_item else None,
                "b_pos_pct": b_item["positive_pct"] if b_item else None,
                "a_net_score": a_item["net_score"] if a_item else None,
                "b_net_score": b_item["net_score"] if b_item else None,
                "a_dominant": a_item["dominant"] if a_item else "Insufficient data",
                "b_dominant": b_item["dominant"] if b_item else "Insufficient data",
            }
        )

    complaints_a = [
        r["review_text"] for r in reviews_a if r["sentiment"] == "Negative"
    ][:6]
    complaints_b = [
        r["review_text"] for r in reviews_b if r["sentiment"] == "Negative"
    ][:6]

    return {
        "product_a": product_a,
        "product_b": product_b,
        "overview_a": ov_a,
        "overview_b": ov_b,
        "aspect_comparison": aspect_comparison,
        "complaints_a": complaints_a,
        "complaints_b": complaints_b,
        "sufficient_a": ov_a["total"] >= 1,
        "sufficient_b": ov_b["total"] >= 1,
    }
