"""CSV and Excel file ingestion, validation, column detection, and export helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")

_REVIEW_COL_HINTS = (
    "review", "comment", "text", "feedback", "tweet", "message", "body", "opinion", "description", "content"
)
_PRODUCT_COL_HINTS = ("product", "entity", "item", "brand", "model", "name", "category", "service")


def load_tabular_file(file_obj: BinaryIO | Path | str, filename: str | None = None) -> pd.DataFrame:
    """Load a CSV or Excel file safely with helpful validation errors."""
    name = filename or (Path(file_obj).name if isinstance(file_obj, (Path, str)) else "")
    ext = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )

    if isinstance(file_obj, BinaryIO) or hasattr(file_obj, "seek"):
        file_obj.seek(0)

    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(file_obj, encoding="utf-8-sig")
            except UnicodeDecodeError:
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                df = pd.read_csv(file_obj, encoding="latin-1")
        else:
            df = pd.read_excel(file_obj, engine="openpyxl" if ext == ".xlsx" else None)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded file is empty and contains no rows or headers.") from exc
    except Exception as exc:
        raise ValueError(f"Could not parse '{name}': {exc}") from exc

    if df is None or df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded file contains no data rows.")

    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_review_column(columns: list[str]) -> str | None:
    """Suggest the most likely review text column name."""
    lower_map = {c.lower(): c for c in columns}
    for hint in _REVIEW_COL_HINTS:
        for low, orig in lower_map.items():
            if hint == low:
                return orig
    for hint in _REVIEW_COL_HINTS:
        for low, orig in lower_map.items():
            if hint in low:
                return orig
    return columns[0] if columns else None


def guess_product_column(columns: list[str]) -> str | None:
    """Suggest the most likely product/entity column name if present."""
    lower_map = {c.lower(): c for c in columns}
    for hint in _PRODUCT_COL_HINTS:
        for low, orig in lower_map.items():
            if hint == low or hint in low:
                return orig
    return None


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8-sig")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Analysis Results") -> bytes:
    """Serialize DataFrame to XLSX bytes for download."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()
