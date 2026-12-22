"""Wrapper around the preserved TF-IDF + Logistic Regression sentiment model.

Reuses `sentiment_model.pkl` and `tfidf_vectorizer.pkl` directly without
retraining, while exposing confidence scores, class probabilities, polarity
scores, fast vectorized batch inference, and per-token linear explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from app_config.settings import load_settings
from src.ml.preprocessing import clean_text

SENTIMENT_CLASSES = ("Negative", "Neutral", "Positive")


@dataclass(frozen=True)
class TokenContribution:
    token: str
    weight: float
    target_class: str


@dataclass(frozen=True)
class PredictionResult:
    raw_text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    sentiment_score: float  # [-1.0, +1.0] where +1 is fully Positive, -1 is fully Negative
    valid: bool = True
    message: str = ""
    top_contributors: list[TokenContribution] = field(default_factory=list)


class SentimentModelService:
    """Thread-safe inference wrapper over the preserved Joblib artifacts."""

    def __init__(self, model_path: Path | None = None, vectorizer_path: Path | None = None) -> None:
        settings = load_settings()
        self.model_path = Path(model_path or settings.model_path)
        self.vectorizer_path = Path(vectorizer_path or settings.vectorizer_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Sentiment model not found: {self.model_path}")
        if not self.vectorizer_path.exists():
            raise FileNotFoundError(f"TF-IDF vectorizer not found: {self.vectorizer_path}")

        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.classes: list[str] = [str(c) for c in self.model.classes_]
        self._feature_names: np.ndarray | None = None
        if hasattr(self.vectorizer, "get_feature_names_out"):
            self._feature_names = self.vectorizer.get_feature_names_out()

    def _compute_score(self, probs: dict[str, float]) -> float:
        """Compute continuous polarity score in [-1, 1] as P(Positive) - P(Negative)."""
        return round(float(probs.get("Positive", 0.0) - probs.get("Negative", 0.0)), 4)

    def _explain_vector(self, row_vector, predicted_class: str, top_k: int = 6) -> list[TokenContribution]:
        """Compute exact linear feature contributions (TF-IDF value * LR coefficient)."""
        if not hasattr(self.model, "coef_") or self._feature_names is None:
            return []
        try:
            class_idx = self.classes.index(predicted_class)
        except ValueError:
            return []

        nonzero_indices = row_vector.indices
        if len(nonzero_indices) == 0:
            return []

        values = row_vector.data
        coefs = self.model.coef_[class_idx, nonzero_indices]
        contribs = values * coefs

        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        results: list[TokenContribution] = []
        for idx in order:
            weight = float(contribs[idx])
            if abs(weight) < 1e-4:
                continue
            token = str(self._feature_names[nonzero_indices[idx]])
            results.append(
                TokenContribution(
                    token=token,
                    weight=round(weight, 4),
                    target_class=predicted_class,
                )
            )
        return results

    def predict_single(self, text: str, include_explanation: bool = True) -> PredictionResult:
        """Predict sentiment, probabilities, confidence, and linear explanation for one text."""
        raw = "" if text is None else str(text)
        if not raw.strip():
            return PredictionResult(
                raw_text=raw,
                cleaned_text="",
                sentiment="Neutral",
                confidence=0.0,
                probabilities={c: 0.0 for c in self.classes},
                sentiment_score=0.0,
                valid=False,
                message="Please enter some text.",
            )

        cleaned = clean_text(raw)
        if not cleaned:
            return PredictionResult(
                raw_text=raw,
                cleaned_text="",
                sentiment="Neutral",
                confidence=0.0,
                probabilities={c: 0.0 for c in self.classes},
                sentiment_score=0.0,
                valid=False,
                message="The entered text contains no usable words after preprocessing.",
            )

        vec = self.vectorizer.transform([cleaned])
        pred = str(self.model.predict(vec)[0])

        if hasattr(self.model, "predict_proba"):
            raw_probs = self.model.predict_proba(vec)[0]
            probs = {cls: round(float(p), 4) for cls, p in zip(self.classes, raw_probs)}
            confidence = round(float(np.max(raw_probs)), 4)
        else:
            probs = {cls: (1.0 if cls == pred else 0.0) for cls in self.classes}
            confidence = 1.0

        contributors = self._explain_vector(vec[0], pred) if include_explanation else []
        return PredictionResult(
            raw_text=raw,
            cleaned_text=cleaned,
            sentiment=pred,
            confidence=confidence,
            probabilities=probs,
            sentiment_score=self._compute_score(probs),
            valid=True,
            message="",
            top_contributors=contributors,
        )

    def predict_batch(self, texts: Iterable[str], include_explanations: bool = False) -> list[PredictionResult]:
        """Fast vectorized batch prediction for multiple reviews."""
        raw_list = ["" if t is None else str(t) for t in texts]
        cleaned_list = [clean_text(t) for t in raw_list]

        valid_indices = [i for i, c in enumerate(cleaned_list) if c]
        results: list[PredictionResult | None] = [None] * len(raw_list)

        if valid_indices:
            valid_cleaned = [cleaned_list[i] for i in valid_indices]
            matrix = self.vectorizer.transform(valid_cleaned)
            preds = self.model.predict(matrix)
            has_proba = hasattr(self.model, "predict_proba")
            proba_matrix = self.model.predict_proba(matrix) if has_proba else None

            for local_pos, orig_idx in enumerate(valid_indices):
                pred = str(preds[local_pos])
                if proba_matrix is not None:
                    row_probs = proba_matrix[local_pos]
                    probs = {cls: round(float(p), 4) for cls, p in zip(self.classes, row_probs)}
                    confidence = round(float(np.max(row_probs)), 4)
                else:
                    probs = {cls: (1.0 if cls == pred else 0.0) for cls in self.classes}
                    confidence = 1.0

                contributors = (
                    self._explain_vector(matrix[local_pos], pred) if include_explanations else []
                )
                results[orig_idx] = PredictionResult(
                    raw_text=raw_list[orig_idx],
                    cleaned_text=cleaned_list[orig_idx],
                    sentiment=pred,
                    confidence=confidence,
                    probabilities=probs,
                    sentiment_score=self._compute_score(probs),
                    valid=True,
                    message="",
                    top_contributors=contributors,
                )

        for i, item in enumerate(results):
            if item is None:
                msg = (
                    "Empty input."
                    if not raw_list[i].strip()
                    else "No usable words after preprocessing."
                )
                results[i] = PredictionResult(
                    raw_text=raw_list[i],
                    cleaned_text="",
                    sentiment="Neutral",
                    confidence=0.0,
                    probabilities={c: 0.0 for c in self.classes},
                    sentiment_score=0.0,
                    valid=False,
                    message=msg,
                )

        return [r for r in results if r is not None]

    def get_model_metadata(self) -> dict:
        """Inspect live loaded model & vectorizer configuration."""
        vocab_size = len(getattr(self.vectorizer, "vocabulary_", {}) or {})
        return {
            "model_type": type(self.model).__name__,
            "vectorizer_type": type(self.vectorizer).__name__,
            "classes": self.classes,
            "vocab_size": vocab_size,
            "max_features": getattr(self.vectorizer, "max_features", None),
            "ngram_range": tuple(getattr(self.vectorizer, "ngram_range", (1, 1))),
            "C": getattr(self.model, "C", None),
            "max_iter": getattr(self.model, "max_iter", None),
            "solver": getattr(self.model, "solver", None),
            "model_file": self.model_path.name,
            "vectorizer_file": self.vectorizer_path.name,
            "model_size_kb": round(self.model_path.stat().st_size / 1024, 1),
            "vectorizer_size_kb": round(self.vectorizer_path.stat().st_size / 1024, 1),
            "supports_probabilities": hasattr(self.model, "predict_proba"),
        }


@lru_cache(maxsize=1)
def get_sentiment_service() -> SentimentModelService:
    """Return a cached singleton instance of SentimentModelService."""
    return SentimentModelService()
