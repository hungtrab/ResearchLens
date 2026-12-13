"""The conference catalog: the papers of the conference crawl in SQLite, searched with its FTS5 full text index.
The search index retains the original catalog records and identifiers."""
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

CONFERENCES = ("ICML", "NeurIPS", "ICLR", "AAAI", "EMNLP", "NAACL", "ACL", "CVPR")
METHOD = "SQLite FTS5 BM25"
SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS catalog(id TEXT PRIMARY KEY, title TEXT, abstract TEXT, authors TEXT, conference TEXT,
                                   year INTEGER, citations INTEGER, payload TEXT);
CREATE INDEX IF NOT EXISTS catalog_year ON catalog(conference, year);
CREATE VIRTUAL TABLE IF NOT EXISTS catalog_fts USING fts5(title, abstract, authors, conference, content='catalog',
                                                          content_rowid='rowid', tokenize='unicode61');
CREATE TABLE IF NOT EXISTS catalog_meta(key TEXT PRIMARY KEY, value TEXT);
"""


def title_key(title):
    """Titles that differ only in case, spaces or punctuation get the same key."""
    return re.sub(r"\W+", "", title.casefold())


def row(paper):
    return (paper["id"], paper["title"], paper.get("abstract", ""), " ".join(paper.get("authors", [])),
            paper["conference"], paper["year"], paper.get("citations", 0), json.dumps(paper, ensure_ascii=False))


class Catalog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """A connection that commits when the block ends and rolls back when it fails."""
        db = sqlite3.connect(self.path, timeout=60)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def sync(self, source):
        """Load the crawl output, unless the database already holds this exact file. A file that fails to load
        leaves the last good catalog in place."""
        source = Path(source)
        if not source.exists():
            return
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        with self.connect() as db:
            if db.execute("SELECT value FROM catalog_meta WHERE key = 'sha256'").fetchone() == (digest,):
                return
            db.execute("DELETE FROM catalog")
            with source.open(encoding="utf-8") as lines:
                papers = (json.loads(line) for line in lines if line.strip())
                db.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?, ?, ?, ?, ?)", map(row, papers))
            db.execute("INSERT INTO catalog_fts(catalog_fts) VALUES ('rebuild')")
            db.execute("INSERT OR REPLACE INTO catalog_meta VALUES ('sha256', ?)", (digest,))

    def get(self, pid):
        with self.connect() as db:
            found = db.execute("SELECT payload FROM catalog WHERE id = ?", (pid,)).fetchone()
        return json.loads(found[0]) if found else None

    def search(self, q="", conference=None, year_min=None, year_max=None, offset=0, limit=20):
        """BM25 over the words of the query, with the title weighted 8 and abstract and authors 2. Without a
        query the newest and most cited papers come first."""
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", q)))[:32]
        if q.strip() and not terms:
            return {"total": 0, "items": [], "method": METHOD}
        join, order, clauses, params = "", "c.year DESC, c.citations DESC, c.title, c.id", [], []
        if terms:
            join = " JOIN catalog_fts ON catalog_fts.rowid = c.rowid"
            order = "bm25(catalog_fts, 8, 2, 2, 1), c.year DESC, c.id"
            clauses.append("catalog_fts MATCH ?")
            params.append(" OR ".join('"' + term.replace('"', '""') + '"' for term in terms))
        if conference:
            clauses.append("c.conference = ?")
            params.append(conference)
        if year_min is not None:
            clauses.append("c.year >= ?")
            params.append(year_min)
        if year_max is not None:
            clauses.append("c.year <= ?")
            params.append(year_max)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connect() as db:
            total = db.execute(f"SELECT COUNT(*) FROM catalog c{join}{where}", params).fetchone()[0]
            rows = db.execute(f"SELECT c.payload FROM catalog c{join}{where} ORDER BY {order} LIMIT ? OFFSET ?",
                              params + [limit, offset]).fetchall()
        return {"total": total, "items": [json.loads(r[0]) for r in rows], "method": METHOD}

    def stats(self):
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM catalog").fetchone()[0]
            rows = db.execute("SELECT conference, year, COUNT(*), SUM(abstract != '') FROM catalog "
                              "GROUP BY conference, year ORDER BY conference, year").fetchall()
        return {"papers": total,
                "coverage": [dict(conference=c, year=y, papers=n, abstracts=a) for c, y, n, a in rows]}
