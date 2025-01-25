from openai import AsyncOpenAI
from typing import List, Tuple

from app.config import settings
from app.embeddings import get_client
from app.vectorstore import store


SYSTEM_PROMPT = """You are a precise document analysis assistant. Answer questions using ONLY the provided context chunks. Follow these rules strictly:

1. Base your answer exclusively on the provided context
2. Cite sources using [Source N] notation for each claim
3. If the context doesn't contain enough information, say so clearly
4. Be concise and factual — no speculation
5. If multiple sources agree, synthesize them into a coherent answer
6. Preserve technical terminology from the source documents"""


async def query(
    question: str, top_k: int = settings.max_context_chunks
) -> dict:
    results = await store.search(question, top_k=top_k)

    if not results:
        return {
            "answer": "No relevant documents found. Please upload documents first.",
            "sources": [],
            "confidence": 0.0,
        }

    context_parts = []
    sources = []

    for i, (chunk, score) in enumerate(results):
        source_label = f"Source {i + 1}"
        context_parts.append(
            f"[{source_label}] (similarity: {score:.3f})\n{chunk['text']}"
        )
        sources.append(
            {
                "index": i + 1,
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                "score": round(score, 4),
                "preview": chunk["text"][:200] + "..."
                if len(chunk["text"]) > 200
                else chunk["text"],
                "metadata": chunk["metadata"],
            }
        )

    context = "\n\n---\n\n".join(context_parts)
    avg_score = sum(s["score"] for s in sources) / len(sources)

    client = get_client()
    response = await client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.1,
        max_tokens=1024,
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": sources,
        "confidence": round(avg_score, 4),
        "model": settings.openai_model,
        "tokens_used": response.usage.total_tokens if response.usage else 0,
    }
