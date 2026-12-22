"""SQLite persistence layer for reviews, aspect mentions, bulk jobs, and AI summaries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app_config.settings import load_settings


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class ReviewDatabase:
    """Thread-friendly SQLite repository storing all real analyzed review data."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or load_settings().database_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bulk_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    valid_count INTEGER NOT NULL,
                    positive_count INTEGER NOT NULL,
                    neutral_count INTEGER NOT NULL,
                    negative_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_name TEXT NOT NULL,
                    review_text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_positive REAL NOT NULL,
                    prob_neutral REAL NOT NULL,
                    prob_negative REAL NOT NULL,
                    sentiment_score REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'single',
                    batch_id INTEGER REFERENCES bulk_jobs(id) ON DELETE SET NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product_name);
                CREATE INDEX IF NOT EXISTS idx_reviews_sentiment ON reviews(sentiment);
                CREATE INDEX IF NOT EXISTS idx_reviews_created_at ON reviews(created_at);

                CREATE TABLE IF NOT EXISTS aspect_mentions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review_id INTEGER NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
                    product_name TEXT NOT NULL,
                    aspect TEXT NOT NULL,
                    raw_mention TEXT NOT NULL,
                    clause TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    backend TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_aspects_product ON aspect_mentions(product_name);
                CREATE INDEX IF NOT EXISTS idx_aspects_aspect ON aspect_mentions(aspect);
                CREATE INDEX IF NOT EXISTS idx_aspects_review ON aspect_mentions(review_id);

                CREATE TABLE IF NOT EXISTS ai_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_name TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    positive_highlights TEXT NOT NULL,
                    complaints TEXT NOT NULL,
                    recommendations TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    review_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_bulk_job(
        self,
        filename: str,
        product_name: str,
        row_count: int,
        valid_count: int,
        positive_count: int,
        neutral_count: int,
        negative_count: int,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bulk_jobs (
                    filename, product_name, row_count, valid_count,
                    positive_count, neutral_count, negative_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    product_name.strip() or "General",
                    row_count,
                    valid_count,
                    positive_count,
                    neutral_count,
                    negative_count,
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def save_review_with_aspects(
        self,
        *,
        product_name: str,
        review_text: str,
        cleaned_text: str,
        sentiment: str,
        confidence: float,
        probabilities: dict[str, float],
        sentiment_score: float,
        aspects: list[dict],
        source: str = "single",
        batch_id: int | None = None,
        created_at: str | None = None,
    ) -> int:
        ts = created_at or _utc_now_iso()
        prod = product_name.strip() or "General"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reviews (
                    product_name, review_text, cleaned_text, sentiment, confidence,
                    prob_positive, prob_neutral, prob_negative, sentiment_score,
                    source, batch_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prod,
                    review_text,
                    cleaned_text,
                    sentiment,
                    float(confidence),
                    float(probabilities.get("Positive", 0.0)),
                    float(probabilities.get("Neutral", 0.0)),
                    float(probabilities.get("Negative", 0.0)),
                    float(sentiment_score),
                    source,
                    batch_id,
                    ts,
                ),
            )
            review_id = int(cur.lastrowid)
            if aspects:
                conn.executemany(
                    """
                    INSERT INTO aspect_mentions (
                        review_id, product_name, aspect, raw_mention, clause,
                        sentiment, confidence, backend, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            review_id,
                            prod,
                            a["aspect"],
                            a["raw_mention"],
                            a["clause"],
                            a["sentiment"],
                            float(a["confidence"]),
                            a["backend"],
                            ts,
                        )
                        for a in aspects
                    ],
                )
            return review_id

    def save_reviews_bulk(self, items: list[dict], batch_id: int | None = None) -> list[int]:
        """Insert a batch of analyzed reviews and their aspects in a single transaction."""
        review_ids: list[int] = []
        with self._connect() as conn:
            for item in items:
                ts = item.get("created_at") or _utc_now_iso()
                prod = (item.get("product_name") or "General").strip() or "General"
                probs = item.get("probabilities") or {}
                cur = conn.execute(
                    """
                    INSERT INTO reviews (
                        product_name, review_text, cleaned_text, sentiment, confidence,
                        prob_positive, prob_neutral, prob_negative, sentiment_score,
                        source, batch_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prod,
                        item["review_text"],
                        item["cleaned_text"],
                        item["sentiment"],
                        float(item["confidence"]),
                        float(probs.get("Positive", 0.0)),
                        float(probs.get("Neutral", 0.0)),
                        float(probs.get("Negative", 0.0)),
                        float(item["sentiment_score"]),
                        item.get("source", "bulk"),
                        batch_id,
                        ts,
                    ),
                )
                rid = int(cur.lastrowid)
                review_ids.append(rid)
                aspects = item.get("aspects") or []
                if aspects:
                    conn.executemany(
                        """
                        INSERT INTO aspect_mentions (
                            review_id, product_name, aspect, raw_mention, clause,
                            sentiment, confidence, backend, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                rid,
                                prod,
                                a["aspect"],
                                a["raw_mention"],
                                a["clause"],
                                a["sentiment"],
                                float(a["confidence"]),
                                a["backend"],
                                ts,
                            )
                            for a in aspects
                        ],
                    )
        return review_ids

    def list_products(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT product_name FROM reviews ORDER BY product_name COLLATE NOCASE ASC"
            ).fetchall()
            return [str(r["product_name"]) for r in rows]

    def get_reviews(
        self,
        *,
        product_name: str | None = None,
        sentiment: str | None = None,
        search: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list = []

        if product_name and product_name != "All Products":
            clauses.append("product_name = ?")
            params.append(product_name)
        if sentiment and sentiment != "All":
            clauses.append("sentiment = ?")
            params.append(sentiment)
        if search and search.strip():
            clauses.append("(review_text LIKE ? OR product_name LIKE ?)")
            term = f"%{search.strip()}%"
            params.extend([term, term])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM reviews {where} ORDER BY created_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_aspects(self, product_name: str | None = None) -> list[dict]:
        if product_name and product_name != "All Products":
            sql = """
                SELECT * FROM aspect_mentions
                WHERE product_name = ?
                ORDER BY created_at DESC, id DESC
            """
            params = (product_name,)
        else:
            sql = "SELECT * FROM aspect_mentions ORDER BY created_at DESC, id DESC"
            params = ()

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_bulk_jobs(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bulk_jobs ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_ai_summary(
        self,
        *,
        product_name: str,
        summary_text: str,
        positive_highlights: list[str],
        complaints: list[str],
        recommendations: list[str],
        provider: str,
        model_name: str,
        review_count: int,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ai_summaries (
                    product_name, summary_text, positive_highlights, complaints,
                    recommendations, provider, model_name, review_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    product_name.strip() or "All Products",
                    summary_text,
                    json.dumps(positive_highlights),
                    json.dumps(complaints),
                    json.dumps(recommendations),
                    provider,
                    model_name,
                    int(review_count),
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_ai_summaries(self, product_name: str | None = None, limit: int = 20) -> list[dict]:
        if product_name and product_name != "All Products":
            sql = "SELECT * FROM ai_summaries WHERE product_name = ? ORDER BY created_at DESC, id DESC LIMIT ?"
            params: tuple = (product_name, int(limit))
        else:
            sql = "SELECT * FROM ai_summaries ORDER BY created_at DESC, id DESC LIMIT ?"
            params = (int(limit),)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            results: list[dict] = []
            for r in rows:
                d = dict(r)
                for field in ("positive_highlights", "complaints", "recommendations"):
                    try:
                        d[field] = json.loads(d[field])
                    except Exception:
                        d[field] = []
                results.append(d)
            return results

    def delete_review(self, review_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM reviews WHERE id = ?", (int(review_id),))

    def clear_all_data(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM aspect_mentions")
            conn.execute("DELETE FROM reviews")
            conn.execute("DELETE FROM bulk_jobs")
            conn.execute("DELETE FROM ai_summaries")

    def get_db_stats(self) -> dict:
        with self._connect() as conn:
            reviews_count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            aspects_count = conn.execute("SELECT COUNT(*) FROM aspect_mentions").fetchone()[0]
            products_count = conn.execute("SELECT COUNT(DISTINCT product_name) FROM reviews").fetchone()[0]
            jobs_count = conn.execute("SELECT COUNT(*) FROM bulk_jobs").fetchone()[0]
            summaries_count = conn.execute("SELECT COUNT(*) FROM ai_summaries").fetchone()[0]
        size_kb = round(self.db_path.stat().st_size / 1024, 1) if self.db_path.exists() else 0.0
        return {
            "db_path": str(self.db_path),
            "size_kb": size_kb,
            "reviews_count": int(reviews_count),
            "aspects_count": int(aspects_count),
            "products_count": int(products_count),
            "jobs_count": int(jobs_count),
            "summaries_count": int(summaries_count),
        }
