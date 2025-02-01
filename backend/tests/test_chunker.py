import pytest
from app.chunker import split_text, count_tokens


def test_split_text_basic():
    text = "Hello world. " * 200
    chunks = split_text(text, doc_id="test-doc", chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(c.doc_id == "test-doc" for c in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_split_text_short():
    text = "Short text."
    chunks = split_text(text, doc_id="short", chunk_size=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."


def test_split_text_empty():
    chunks = split_text("", doc_id="empty")
    assert len(chunks) == 0


def test_count_tokens():
    tokens = count_tokens("Hello world")
    assert tokens > 0
    assert isinstance(tokens, int)


def test_chunk_metadata():
    chunks = split_text("Test content", doc_id="meta", metadata={"source": "test"})
    assert chunks[0].metadata == {"source": "test"}
