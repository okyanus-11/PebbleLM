from pathlib import Path

import pytest

import pebble.knowledge as knowledge_module
from pebble.knowledge import KnowledgeStore


def test_knowledge_store_remembers_searches_and_forgets(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    memory_id = store.remember("My preferred editor is VS Code.")
    assert store.search("preferred editor")[0]["id"] == memory_id
    assert store.forget(memory_id)
    assert not store.forget(memory_id)
    assert store.search("preferred editor") == []
    store.close()


def test_learn_path_indexes_supported_documents(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "guide.md").write_text("A reliable release needs repeatable tests.", encoding="utf-8")
    (notes / "readme.txt").write_text("Local-first software protects private data.", encoding="utf-8")
    (notes / "image.png").write_bytes(b"not text")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")

    files, chunks = store.learn_path(notes)

    assert files == 2
    assert chunks == 2
    assert store.search("repeatable tests")
    assert store.search("private data")
    store.close()


def test_learn_path_skips_sensitive_and_generated_locations(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "notes.md").write_text("safe project notes", encoding="utf-8")
    (root / ".env").write_text("API_KEY=never-index", encoding="utf-8")
    (root / ".env.production").write_text("TOKEN=never-index", encoding="utf-8")
    (root / "secrets.json").write_text('{"token":"never-index"}', encoding="utf-8")
    (root / "private.key").write_text("private key material", encoding="utf-8")
    ssh = root / ".ssh"
    ssh.mkdir()
    (ssh / "notes.txt").write_text("sensitive directory content", encoding="utf-8")
    generated = root / "node_modules"
    generated.mkdir()
    (generated / "package.txt").write_text("generated dependency content", encoding="utf-8")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")

    files, chunks = store.learn_path(root)

    assert files == 1
    assert chunks == 1
    assert store.search("safe project notes")
    assert not store.search("never-index")
    assert not store.search("sensitive directory")
    assert not store.search("generated dependency")
    store.close()


def test_learn_path_skips_oversized_documents(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "large.txt").write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(knowledge_module, "MAX_DOCUMENT_BYTES", 50)
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")

    assert store.learn_path(notes) == (0, 0)
    store.close()


def test_learn_path_rejects_symbolic_link(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("private notes", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable on this platform.")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")

    with pytest.raises(ValueError, match="Symbolic links are not indexed"):\n        store.learn_path(link)
    store.close()


def test_context_respects_character_budget(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.add_text("This is a long paragraph containing context material. " * 15)
    context, results = store.context("paragraph", max_chars=256)
    assert len(context) <= 256
    assert results
    assert store.context("paragraph", max_chars=0) == ("", [])
    store.close()
