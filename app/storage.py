"""SQLite persistence for notes.

IDs:
- starter notes keep their original IDs N001-N012;
- user notes get U0001, U0002, ... from an AUTOINCREMENT counter, so they can
  never collide with N-ids and are never reused, even after a delete.

Ownership (only used when Supabase login is on, see app/auth.py):
- `user_id` is the Supabase user id of the note's owner;
- notes with user_id NULL (starter notes, notes saved while login was off) are
  shared and visible to every user, but only their owner can delete a note.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = Path(os.environ.get("NOTES_DB", ROOT / "notes.db"))
STARTER_FILE = ROOT / "data" / "starter_notes.json"

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id          TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    category    TEXT NOT NULL,
    uncertain   INTEGER NOT NULL,
    confidence  REAL NOT NULL,
    created_at  TEXT NOT NULL,
    user_id     TEXT
);
CREATE TABLE IF NOT EXISTS user_id_counter (n INTEGER PRIMARY KEY AUTOINCREMENT);
"""


class NoteStore:
    def __init__(self, db_path=DEFAULT_DB):
        self.db_path = str(db_path)
        with self._conn() as c:
            c.executescript(SCHEMA)
            # Databases created before logins existed lack the user_id column.
            if "user_id" not in [r["name"] for r in c.execute("PRAGMA table_info(notes)")]:
                c.execute("ALTER TABLE notes ADD COLUMN user_id TEXT")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _row(r):
        return {"id": r["id"], "text": r["text"], "category": r["category"],
                "uncertain": bool(r["uncertain"]), "confidence": r["confidence"], "created_at": r["created_at"]}

    def _insert(self, conn, note_id, text, pred, user_id=None):
        conn.execute(
            "INSERT INTO notes (id, text, category, uncertain, confidence, created_at, user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (note_id, text, pred.category, int(pred.uncertain), pred.confidence,
             datetime.now(timezone.utc).isoformat(timespec="seconds"), user_id),
        )

    def add(self, text, pred, user_id=None):
        """Save a user note with a new U-id. `pred` is a classifier Prediction."""
        with self._conn() as c:
            n = c.execute("INSERT INTO user_id_counter DEFAULT VALUES").lastrowid
            note_id = f"U{n:04d}"
            self._insert(c, note_id, text, pred, user_id)
            return self._row(c.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone())

    def load_starter(self, classifier, path=STARTER_FILE):
        """Insert starter notes with their own IDs. Returns how many were new (0 on a second run)."""
        notes = json.loads(Path(path).read_text(encoding="utf-8"))
        added = 0
        with self._conn() as c:
            for n in notes:
                if c.execute("SELECT 1 FROM notes WHERE id = ?", (n["id"],)).fetchone():
                    continue
                self._insert(c, n["id"], n["text"], classifier.predict(n["text"]))
                added += 1
        return added

    def list(self, category=None, user_id=None):
        """category: one of the four labels, 'Uncertain', or None for all.
        user_id: with login on, that user's notes plus shared notes; None = all notes."""
        where, args = [], []
        if category == "Uncertain":
            where.append("uncertain = 1")
        elif category:
            where.append("category = ?")
            args.append(category)
        if user_id is not None:
            where.append("(user_id = ? OR user_id IS NULL)")
            args.append(user_id)
        sql = "SELECT * FROM notes" + (" WHERE " + " AND ".join(where) if where else "")
        with self._conn() as c:
            return [self._row(r) for r in c.execute(sql + " ORDER BY created_at, id", args)]

    def get(self, note_id):
        with self._conn() as c:
            r = c.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
            return self._row(r) if r else None

    def delete(self, note_id, user_id=None):
        """With login on (user_id given), only the note's owner can delete it."""
        sql, args = "DELETE FROM notes WHERE id = ?", [note_id]
        if user_id is not None:
            sql += " AND user_id = ?"
            args.append(user_id)
        with self._conn() as c:
            return c.execute(sql, args).rowcount > 0
