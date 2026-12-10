"""Offline personal memory and local-document retrieval."""
from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SUPPORTED = {".txt", ".md", ".rst", ".text", ".log"}
IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".ssh", ".aws", ".gnupg", ".kube",
    ".venv", "venv", "node_modules", "__pycache__", ".tox",
}
SENSITIVE_NAMES = {
    ".env", ".envrc", ".npmrc", ".pypirc", ".netrc",
    "credentials.json", "secrets.json", "id_rsa", "id_ed25519",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".crt", ".cer", ".der"}
MAX_DOCUMENT_BYTES = 1_000_000
MAX_DOCUMENT_FILES = 1_000
WORDS = re.compile(r"[\\w'-]{2,}", re.UNICODE)


class KnowledgeStore:
    def __init__(self, path="data/pebble-knowledge.sqlite3"):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.execute("""CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL,
            content TEXT NOT NULL, created_at TEXT NOT NULL)""")
        self.db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS items_fts
            USING fts5(content, source, content='items', content_rowid='id')""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
            INSERT INTO items_fts(rowid, content, source) VALUES(new.id, new.content, new.source);
        END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
            INSERT INTO items_fts(items_fts, rowid, content, source)
            VALUES('delete', old.id, old.content, old.source);
        END""")
        self.db.commit()

    def close(self):
        self.db.close()

    def _insert(self, kind, source, content):
        content = str(content).strip()
        if not content:
            raise ValueError("Content cannot be empty.")
        cur = self.db.execute(
            "INSERT INTO items(kind,source,content,created_at) VALUES(?,?,?,?)",
            (kind, str(source), content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()
        return cur.lastrowid

    def remember(self, content):
        return self._insert("memory", "personal memory", content)

    def forget(self, item_id):
        cur = self.db.execute("DELETE FROM items WHERE id=? AND kind='memory'", (int(item_id),))
        self.db.commit()
        return cur.rowcount > 0

    def add_text(self, content, source="manual text", chunk_chars=1000, overlap=120):
        if chunk_chars < 200 or overlap < 0 or overlap >= chunk_chars:
            raise ValueError("Invalid chunk size or overlap.")
        text = str(content).replace("\\r\\n", "\\n").replace("\\r", "\\n").strip()
        paragraphs = [p.strip() for p in re.split(r"\\n\\s*\\n", text) if p.strip()]
        chunks, current = [], ""
        for paragraph in paragraphs:
            while len(paragraph) > chunk_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(paragraph[:chunk_chars])
                paragraph = paragraph[chunk_chars-overlap:]
            candidate = (current + "\\n\\n" + paragraph).strip() if current else paragraph
            if current and len(candidate) > chunk_chars:
                chunks.append(current)
                current = paragraph
            else:
                current = candidate
        if current:
            chunks.append(current)
        for index, chunk in enumerate(chunks, 1):
            self._insert("document", f"{source} [chunk {index}/{len(chunks)}]", chunk)
        return len(chunks)

    @staticmethod
    def _is_indexable_file(file: Path) -> bool:
        """Reject links, secret material, generated folders and oversized documents."""
        if file.is_symlink() or file.suffix.lower() not in SUPPORTED:
            return False
        if any(part.lower() in IGNORED_DIRS for part in file.parts):
            return False
        name = file.name.lower()
        if name in SENSITIVE_NAMES or name.startswith(".env."):
            return False
        if file.suffix.lower() in SENSITIVE_SUFFIXES:
            return False
        try:
            return file.is_file() and file.stat().st_size <= MAX_DOCUMENT_BYTES
        except OSError:
            return False

    @classmethod
    def _iter_source_files(cls, path: Path):
        """Yield a deterministic, bounded set of supported regular text files."""
        if path.is_file():
            if cls._is_indexable_file(path):
                yield path
            return

        emitted = 0
        for current, directories, filenames in os.walk(path, followlinks=False):
            directories[:] = [
                name for name in directories
                if name.lower() not in IGNORED_DIRS and not (Path(current) / name).is_symlink()
            ]
            for filename in sorted(filenames):
                candidate = Path(current) / filename
                if not cls._is_indexable_file(candidate):
                    continue
                yield candidate
                emitted += 1
                if emitted >= MAX_DOCUMENT_FILES:
                    return

    def learn_path(self, source_path):
        path = Path(source_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Knowledge source not found: {path}")
        if path.is_symlink():
            raise ValueError("Symbolic links are not indexed; select the original file or directory.")
        files = list(self._iter_source_files(path))
        count = 0
        for file in files:
            try:
                content = file.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{file} is not valid UTF-8 text.") from exc
            except OSError as exc:
                # Files can disappear or become unreadable during a directory scan.
                continue
            count += self.add_text(content, str(file))
        return len(files), count

    def search(self, query, limit=5):
        words = list(dict.fromkeys(WORDS.findall(str(query).lower())))[:12]
        if not words:
            return []
        expression = " OR ".join('"' + word.replace('"', '""') + '"' for word in words)
        try:
            rows = self.db.execute("""SELECT i.id,i.kind,i.source,i.content,i.created_at
                FROM items_fts JOIN items i ON i.id=items_fts.rowid
                WHERE items_fts MATCH ? ORDER BY bm25(items_fts) LIMIT ?""",
                (expression, max(0, min(int(limit), 100)))).fetchall()
        except sqlite3.OperationalError:
            rows = self.db.execute("""SELECT id,kind,source,content,created_at
                FROM items WHERE content LIKE ? ORDER BY id DESC LIMIT ?""",
                ("%" + words[0] + "%", max(0, min(int(limit), 100)))).fetchall()
        return [{"id":r[0],"kind":r[1],"source":r[2],"content":r[3],"created_at":r[4]}
                for r in rows]

    def context(self, query, limit=4, max_chars=5000):
        if max_chars <= 0:
            return "", []
        results = self.search(query, limit)
        blocks, used = [], 0
        for item in results:
            separator = "\\n\\n" if blocks else ""
            block = f"[{item['kind']} #{item['id']} | {item['source']}]\\n{item['content']}"
            available = max_chars - used - len(separator)
            if available <= 0:
                break
            if len(block) > available:
                if available > 100:
                    blocks.append(separator + block[:available])
                    used = max_chars
                break
            blocks.append(separator + block)
            used += len(separator) + len(block)
        return "".join(blocks), results

    def stats(self):
        memories = self.db.execute("SELECT COUNT(*) FROM items WHERE kind='memory'").fetchone()[0]
        chunks = self.db.execute("SELECT COUNT(*) FROM items WHERE kind='document'").fetchone()[0]
        return {"memories": memories, "chunks": chunks, "database": str(self.path)}
