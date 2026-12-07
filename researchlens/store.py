"""SQLite persistence: the paper payloads, each browser profile's saved papers and search history, and the
papers imported from the conference catalog. Profiles are anonymous browser sessions."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS papers(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS saved(profile TEXT NOT NULL, paper_id TEXT NOT NULL REFERENCES papers(id),
    created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(profile, paper_id));
CREATE TABLE IF NOT EXISTS history(profile TEXT NOT NULL, query TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS imported(paper_id TEXT PRIMARY KEY REFERENCES papers(id), created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS import_aliases(external_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id));
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def ingest(self, papers):
        with self.connect() as db:
            db.executemany("INSERT INTO papers(id, payload) VALUES (?, ?) "
                           "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                           [(p["id"], json.dumps(p)) for p in papers])

    def saved(self, profile):
        with self.connect() as db:
            rows = db.execute("SELECT paper_id FROM saved WHERE profile=? ORDER BY created, paper_id", (profile,))
            return [r[0] for r in rows]

    def save(self, profile, pid):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO saved(profile, paper_id) VALUES (?, ?)", (profile, pid))

    def remove(self, profile, pid):
        with self.connect() as db:
            db.execute("DELETE FROM saved WHERE profile=? AND paper_id=?", (profile, pid))

    def remember(self, profile, query):
        """Keep the last 20 queries of a profile."""
        with self.connect() as db:
            db.execute("INSERT INTO history(profile, query) VALUES (?, ?)", (profile, query))
            db.execute("DELETE FROM history WHERE profile=? AND rowid NOT IN "
                       "(SELECT rowid FROM history WHERE profile=? ORDER BY rowid DESC LIMIT 20)", (profile, profile))

    def history(self, profile):
        with self.connect() as db:
            rows = db.execute("SELECT query FROM history WHERE profile=? ORDER BY rowid DESC LIMIT 8", (profile,))
            return [r[0] for r in rows]

    def imported(self):
        with self.connect() as db:
            rows = db.execute("SELECT p.payload FROM papers p JOIN imported i ON i.paper_id=p.id ORDER BY i.created, p.id")
            return [json.loads(r[0]) for r in rows]

    def imported_alias(self, pid):
        with self.connect() as db:
            row = db.execute("SELECT paper_id FROM import_aliases WHERE external_id=?", (pid,)).fetchone()
        return row[0] if row else None

    def persist_import(self, paper, aliases):
        with self.connect() as db:
            db.execute("INSERT INTO papers(id, payload) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                       (paper["id"], json.dumps(paper)))
            db.execute("INSERT OR IGNORE INTO imported(paper_id) VALUES (?)", (paper["id"],))
            db.executemany("INSERT OR REPLACE INTO import_aliases(external_id, paper_id) VALUES (?, ?)",
                           [(alias, paper["id"]) for alias in aliases])

    def aliases(self):
        with self.connect() as db:
            return dict(db.execute("SELECT external_id, paper_id FROM import_aliases"))

    def remember_aliases(self, pid, aliases):
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO import_aliases(external_id, paper_id) VALUES (?, ?)",
                           [(alias, pid) for alias in aliases])
