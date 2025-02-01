import pytest
from app.parsers import parse_txt, parse_file


def test_parse_txt():
    text = parse_txt(b"Hello world")
    assert text == "Hello world"


def test_parse_txt_unicode():
    text = parse_txt("Héllo wörld".encode("utf-8"))
    assert "Héllo" in text


def test_parse_file_unsupported():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_file("test.xyz", b"content")


def test_parse_file_txt():
    text = parse_file("readme.txt", b"Some content here")
    assert text == "Some content here"


def test_parse_file_md():
    text = parse_file("doc.md", b"# Heading\nParagraph")
    assert "# Heading" in text
