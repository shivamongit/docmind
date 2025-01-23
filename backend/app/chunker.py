import tiktoken
from typing import List
from dataclasses import dataclass

from app.config import settings


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    metadata: dict


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    enc = tiktoken.get_encoding(model)
    return len(enc.encode(text))


def split_text(
    text: str,
    doc_id: str,
    metadata: dict | None = None,
    chunk_size: int = settings.chunk_size,
    overlap: int = settings.chunk_overlap,
) -> List[Chunk]:
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks: List[Chunk] = []
    start = 0
    idx = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens).strip()

        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_index=idx,
                    metadata=metadata or {},
                )
            )
            idx += 1

        if end >= len(tokens):
            break
        start = end - overlap

    return chunks
