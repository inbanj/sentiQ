"""Documented evaluation metrics from the original repository notebook.

These figures represent the preserved model's offline benchmark evaluation
(from `sentiment_analysis_system.ipynb` and `README.md`) — NOT live user data.
They are displayed strictly in the Model Evaluation section.
"""

from __future__ import annotations

from pathlib import Path

from app_config.settings import load_settings

NOTEBOOK_EVALUATION = {
    "dataset_total": 51_102,
    "train_samples": 40_881,
    "validation_samples": 10_221,
    "class_distribution": {
        "Negative": 19_021,
        "Positive": 16_466,
        "Neutral": 15_615,
    },
    "model_comparison": [
        {"Model": "Logistic Regression", "Accuracy": 0.8418, "Macro F1": 0.84},
        {"Model": "Multinomial Naive Bayes", "Accuracy": 0.7500, "Macro F1": 0.75},
    ],
    "per_class_metrics": [
        {"Class": "Negative", "Precision": 0.82, "Recall": 0.89, "F1-score": 0.85},
        {"Class": "Neutral", "Precision": 0.86, "Recall": 0.78, "F1-score": 0.82},
        {"Class": "Positive", "Precision": 0.85, "Recall": 0.86, "F1-score": 0.85},
    ],
    "external_validation_accuracy": 0.8418,
    "confusion_matrix_images": [
        ("Logistic Regression Confusion Matrix", "logistic_regression_confusion_matrix.png"),
        ("Model Accuracy Comparison", "model_comparison.png"),
        ("Naive Bayes Confusion Matrix", "naive_bayes_confusion_matrix.png"),
        ("Training Sentiment Distribution", "sentiment_distribution.png"),
    ],
}


def get_available_eval_images() -> list[tuple[str, Path]]:
    """Return existing evaluation chart PNG paths from the repository images/ dir."""
    images_dir = load_settings().images_dir
    found: list[tuple[str, Path]] = []
    for title, filename in NOTEBOOK_EVALUATION["confusion_matrix_images"]:
        path = images_dir / filename
        if path.exists():
            found.append((title, path))
    return found
