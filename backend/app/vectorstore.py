import faiss
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple

from app.config import settings
from app.chunker import Chunk
from app.embeddings import embed_texts, embed_query


class VectorStore:
    def __init__(self):
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: List[dict] = []
        self._index_path = Path(settings.index_dir) / "faiss.index"
        self._meta_path = Path(settings.index_dir) / "metadata.json"
        self._load()

    def _load(self):
        if self._index_path.exists() and self._meta_path.exists():
            self.index = faiss.read_index(str(self._index_path))
            with open(self._meta_path, "r") as f:
                self.chunks = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(settings.embedding_dim)
            self.chunks = []

    def _save(self):
        Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self._index_path))
        with open(self._meta_path, "w") as f:
            json.dump(self.chunks, f)

    async def add_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = await embed_texts(texts)

        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        for chunk in chunks:
            self.chunks.append(
                {
                    "text": chunk.text,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                }
            )

        self._save()
        return len(chunks)

    async def search(
        self, query: str, top_k: int = settings.max_context_chunks
    ) -> List[Tuple[dict, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = await embed_query(query)
        query_vec = query_vec.reshape(1, -1)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))
        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or score < settings.similarity_threshold:
                continue
            results.append((self.chunks[idx], float(score)))

        return results

    def delete_document(self, doc_id: str) -> int:
        indices_to_keep = [
            i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id
        ]
        removed = len(self.chunks) - len(indices_to_keep)

        if removed == 0:
            return 0

        if not indices_to_keep:
            self.index = faiss.IndexFlatIP(settings.embedding_dim)
            self.chunks = []
        else:
            vectors = np.array(
                [self.index.reconstruct(i) for i in indices_to_keep], dtype=np.float32
            )
            self.index = faiss.IndexFlatIP(settings.embedding_dim)
            self.index.add(vectors)
            self.chunks = [self.chunks[i] for i in indices_to_keep]

        self._save()
        return removed

    def get_documents(self) -> List[dict]:
        seen = {}
        for chunk in self.chunks:
            doc_id = chunk["doc_id"]
            if doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "metadata": chunk["metadata"],
                    "chunk_count": 0,
                }
            seen[doc_id]["chunk_count"] += 1
        return list(seen.values())

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)


store = VectorStore()
