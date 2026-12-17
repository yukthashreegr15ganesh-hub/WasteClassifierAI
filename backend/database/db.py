"""SQLite persistence layer for prediction history."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.app.config import DB_PATH


class PredictionDatabase:
    """Thread-safe SQLite manager for prediction history records."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create predictions table if it does not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_filename TEXT NOT NULL,
                    image_format TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    image_size_bytes INTEGER NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    top_three_json TEXT NOT NULL,
                    gradcam_available INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def is_ready(self) -> bool:
        """Check whether the SQLite database responds to queries."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def insert_prediction(
        self,
        *,
        image_filename: str,
        image_format: str,
        image_width: int,
        image_height: int,
        image_size_bytes: int,
        image_sha256: str,
        predicted_category: str,
        confidence: float,
        top_three: list[dict],
        gradcam_available: bool,
    ) -> tuple[int, str]:
        """Insert a prediction record and return (id, created_at_iso)."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    image_filename,
                    image_format,
                    image_width,
                    image_height,
                    image_size_bytes,
                    image_sha256,
                    predicted_category,
                    confidence,
                    top_three_json,
                    gradcam_available,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_filename,
                    image_format,
                    int(image_width),
                    int(image_height),
                    int(image_size_bytes),
                    image_sha256,
                    predicted_category,
                    float(confidence),
                    json.dumps(top_three),
                    1 if gradcam_available else 0,
                    created_at,
                ),
            )
            return int(cursor.lastrowid), created_at

    def list_predictions(self, limit: int = 100) -> tuple[list[dict], dict]:
        """Return recent prediction items and aggregate summary statistics."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            all_cats = conn.execute(
                "SELECT predicted_category FROM predictions"
            ).fetchall()

        items: list[dict] = []
        for row in rows:
            items.append(
                {
                    "id": int(row["id"]),
                    "image_filename": row["image_filename"],
                    "image_format": row["image_format"],
                    "image_width": int(row["image_width"]),
                    "image_height": int(row["image_height"]),
                    "image_size_bytes": int(row["image_size_bytes"]),
                    "image_sha256": row["image_sha256"],
                    "predicted_category": row["predicted_category"],
                    "confidence": float(row["confidence"]),
                    "top_three": json.loads(row["top_three_json"]),
                    "gradcam_available": bool(row["gradcam_available"]),
                    "created_at": row["created_at"],
                }
            )

        counts = Counter(r["predicted_category"] for r in all_cats)
        total_predictions = sum(counts.values())
        most_frequent = counts.most_common(1)[0][0] if counts else None
        summary = {
            "total_predictions": total_predictions,
            "most_frequent_category": most_frequent,
            "category_distribution": dict(counts),
        }
        return items, summary

    def delete_prediction(self, prediction_id: int) -> bool:
        """Delete a prediction record by ID; return True if a row was deleted."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM predictions WHERE id = ?",
                (prediction_id,),
            )
            return cursor.rowcount > 0
