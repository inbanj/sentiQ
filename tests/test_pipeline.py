"""Comprehensive verification tests for ML, ABSA, IO, SQLite, analytics, and comparison."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.database import ReviewDatabase
from src.ml.aspect_analyzer import AspectAnalyzerService
from src.ml.preprocessing import clean_text, split_into_clauses
from src.ml.sentiment_model import SentimentModelService
from src.services.analysis_service import (
    aggregate_aspect_metrics,
    compute_overview_metrics,
)
from src.services.data_io import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    guess_product_column,
    guess_review_column,
    load_tabular_file,
)
from src.services.llm_service import generate_review_summary


@pytest.fixture(scope="module")
def sentiment_svc() -> SentimentModelService:
    return SentimentModelService()


@pytest.fixture(scope="module")
def absa_svc() -> AspectAnalyzerService:
    return AspectAnalyzerService()


@pytest.fixture()
def temp_db(tmp_path: Path) -> ReviewDatabase:
    return ReviewDatabase(db_path=tmp_path / "test_reviews.db")


def test_clean_text_preserves_negations() -> None:
    cleaned = clean_text("I am NOT happy with @brand https://example.com #fail!!!")
    assert "not" in cleaned
    assert "http" not in cleaned
    assert "brand" not in cleaned
    assert "fail" not in cleaned
    assert "!" not in cleaned


def test_existing_sentiment_prediction_three_classes(sentiment_svc: SentimentModelService) -> None:
    meta = sentiment_svc.get_model_metadata()
    assert meta["classes"] == ["Negative", "Neutral", "Positive"]
    assert meta["vocab_size"] == 5000
    assert meta["supports_probabilities"] is True

    pos = sentiment_svc.predict_single("Camera quality is excellent.")
    neg = sentiment_svc.predict_single("Battery backup is terrible.")
    assert pos.valid and pos.sentiment == "Positive" and 0.0 < pos.confidence <= 1.0
    assert neg.valid and neg.sentiment == "Negative" and 0.0 < neg.confidence <= 1.0
    assert abs(sum(pos.probabilities.values()) - 1.0) < 0.01
    assert len(pos.top_contributors) > 0


def test_empty_and_invalid_inputs(sentiment_svc: SentimentModelService, absa_svc: AspectAnalyzerService) -> None:
    for bad in ["", "    ", "!!! ??? 12345", "https://example.com @user #tag"]:
        pred = sentiment_svc.predict_single(bad)
        assert pred.valid is False
        assert pred.message
        assert absa_svc.analyze_text(bad) == []


def test_batch_prediction_handles_mixed_valid_and_invalid(sentiment_svc: SentimentModelService) -> None:
    texts = ["Display is beautiful.", "", "Battery backup is terrible.", "!!!"]
    results = sentiment_svc.predict_batch(texts)
    assert len(results) == 4
    assert results[0].valid and results[0].sentiment == "Positive"
    assert results[1].valid is False
    assert results[2].valid and results[2].sentiment == "Negative"
    assert results[3].valid is False


def test_clause_splitting_multi_aspect_sentence() -> None:
    clauses = split_into_clauses("The camera performs well, but charging is slow.")
    assert len(clauses) == 2
    assert "camera" in clauses[0].lower()
    assert "charging" in clauses[1].lower()


def test_aspect_extraction_prompt_examples(absa_svc: AspectAnalyzerService) -> None:
    expected = [
        ("Camera quality is excellent.", {"Camera": "Positive"}),
        ("Battery backup is terrible.", {"Battery": "Negative"}),
        ("Display is beautiful.", {"Display": "Positive"}),
        ("The camera performs well, but charging is slow.", {"Camera": "Positive", "Charging": "Negative"}),
    ]
    for sentence, target_map in expected:
        extracted = absa_svc.analyze_text(sentence, product_name="Samsung Galaxy S24")
        got_map = {a.aspect: a.sentiment for a in extracted}
        for aspect, sentiment in target_map.items():
            assert aspect in got_map, f"Missing aspect {aspect} in {got_map} for {sentence!r}"
            assert got_map[aspect] == sentiment, f"Expected {aspect}={sentiment}, got {got_map[aspect]}"


def test_csv_and_excel_roundtrip_and_invalid_files() -> None:
    df = pd.DataFrame(
        {
            "Product Name": ["Galaxy S24", "iPhone 16", "Galaxy S24"],
            "Customer Review": ["Camera quality is excellent.", None, "Battery backup is terrible."],
        }
    )
    assert guess_review_column(list(df.columns)) == "Customer Review"
    assert guess_product_column(list(df.columns)) == "Product Name"

    csv_bytes = dataframe_to_csv_bytes(df)
    loaded_csv = load_tabular_file(io.BytesIO(csv_bytes), filename="reviews.csv")
    assert len(loaded_csv) == 3

    xlsx_bytes = dataframe_to_excel_bytes(df)
    loaded_xlsx = load_tabular_file(io.BytesIO(xlsx_bytes), filename="reviews.xlsx")
    assert len(loaded_xlsx) == 3

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_tabular_file(io.BytesIO(b"hello"), filename="notes.txt")

    with pytest.raises(ValueError, match="empty"):
        load_tabular_file(io.BytesIO(b""), filename="empty.csv")


def test_sqlite_persistence_and_dashboard_metrics(
    temp_db: ReviewDatabase,
    sentiment_svc: SentimentModelService,
    absa_svc: AspectAnalyzerService,
) -> None:
    comments = [
        ("Samsung Galaxy S24", "Camera quality is excellent."),
        ("Samsung Galaxy S24", "Battery backup is terrible."),
        ("iPhone 16", "Display is beautiful."),
        ("iPhone 16", "The camera performs well, but charging is slow."),
    ]
    for prod, text in comments:
        pred = sentiment_svc.predict_single(text)
        asps = absa_svc.analyze_text(text, product_name=prod)
        temp_db.save_review_with_aspects(
            product_name=prod,
            review_text=pred.raw_text,
            cleaned_text=pred.cleaned_text,
            sentiment=pred.sentiment,
            confidence=pred.confidence,
            probabilities=pred.probabilities,
            sentiment_score=pred.sentiment_score,
            aspects=[
                {
                    "aspect": a.aspect,
                    "raw_mention": a.raw_mention,
                    "clause": a.clause,
                    "sentiment": a.sentiment,
                    "confidence": a.confidence,
                    "backend": a.backend,
                }
                for a in asps
            ],
        )

    assert sorted(temp_db.list_products()) == ["Samsung Galaxy S24", "iPhone 16"]
    all_reviews = temp_db.get_reviews()
    assert len(all_reviews) == 4

    ov = compute_overview_metrics(all_reviews)
    assert ov["total"] == 4
    assert ov["positive"] + ov["neutral"] + ov["negative"] == 4
    assert abs((ov["positive_pct"] + ov["neutral_pct"] + ov["negative_pct"]) - 100.0) <= 0.2

    s24_aspects = aggregate_aspect_metrics(temp_db.get_aspects("Samsung Galaxy S24"))
    s24_map = {a["aspect"]: a for a in s24_aspects}
    assert s24_map["Camera"]["dominant"] == "Positive"
    assert s24_map["Battery"]["dominant"] == "Negative"

    # Delete cascade removes aspects cleanly
    first_id = all_reviews[0]["id"]
    temp_db.delete_review(first_id)
    assert len(temp_db.get_reviews()) == 3


def test_local_summary_fallback_grounded(sentiment_svc: SentimentModelService, absa_svc: AspectAnalyzerService) -> None:
    reviews = [
        sentiment_svc.predict_single("Camera quality is excellent."),
        sentiment_svc.predict_single("Battery backup is terrible."),
    ]
    rev_dicts = [
        {"sentiment": r.sentiment, "confidence": r.confidence, "sentiment_score": r.sentiment_score}
        for r in reviews
    ]
    ov = compute_overview_metrics(rev_dicts)
    asps = [
        {"aspect": "Camera", "clause": "Camera quality is excellent", "sentiment": "Positive", "confidence": 0.7},
        {"aspect": "Battery", "clause": "Battery backup is terrible", "sentiment": "Negative", "confidence": 0.7},
    ]
    agg = aggregate_aspect_metrics(asps)
    summary = generate_review_summary(
        product_name="Samsung Galaxy S24",
        overview=ov,
        aspect_summary=agg,
        sample_positive=["Camera quality is excellent."],
        sample_negative=["Battery backup is terrible."],
        sample_neutral=[],
    )
    assert "Camera" in summary.summary_text
    assert "Battery" in summary.summary_text
    assert summary.provider in {"groq", "local_fallback"}
