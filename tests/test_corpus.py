import pytest

from pebble.corpus import load_corpus


def test_directory_corpus_is_recursive_and_deterministic(tmp_path):
    (tmp_path / "b.txt").write_text("Second document", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "a.md").write_text("First document", encoding="utf-8")
    (nested / "ignored.json").write_text("ignored", encoding="utf-8")
    text, stats = load_corpus(tmp_path)
    assert text == "Second document\n\nFirst document"
    assert stats["source_files"] == stats["documents"] == 2


def test_duplicate_and_empty_documents_are_skipped(tmp_path):
    (tmp_path / "one.txt").write_text("same text", encoding="utf-8")
    (tmp_path / "two.txt").write_text("same text", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    text, stats = load_corpus(tmp_path)
    assert text == "same text"
    assert stats["duplicate_files"] == 1
    assert stats["empty_files"] == 1


def test_utf8_bom_is_removed(tmp_path):
    file_path = tmp_path / "bom.txt"
    file_path.write_bytes(b"\xef\xbb\xbfhello")
    assert load_corpus(file_path)[0] == "hello"


def test_invalid_utf8_reports_the_file(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"\xff")
    with pytest.raises(ValueError, match="bad.txt"):
        load_corpus(tmp_path)


def test_missing_path_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "missing")


def test_empty_directory_is_rejected(tmp_path):
    (tmp_path / "data.csv").write_text("ignored", encoding="utf-8")
    with pytest.raises(ValueError, match="No non-empty"):
        load_corpus(tmp_path)
