# docmind

RAG-powered document intelligence. Upload documents, ask questions, get cited answers.

## What it does

1. **Upload** — Drop PDFs, DOCX, TXT, or Markdown files
2. **Chunk & Embed** — Splits documents using tiktoken, generates embeddings via OpenAI `text-embedding-3-small`
3. **Index** — Stores normalized vectors in FAISS (IndexFlatIP) for cosine similarity search
4. **Query** — Finds the most relevant chunks, builds a context window, and generates cited answers with GPT-4o-mini
5. **Cite** — Every claim in the answer links back to a specific source chunk with a similarity score

## Architecture

```
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  React   │────▶│ FastAPI  │────▶│  FAISS   │────▶│  OpenAI  │
│  Frontend│◀────│  Backend │◀────│  Index   │     │  GPT-4o  │
└──────────┘     └──────────┘     └──────────┘     └──────────┘
                      │
                 ┌────┴────┐
                 │ Parsers │
                 │ PDF/DOCX│
                 │ TXT/MD  │
                 └─────────┘
```

**Key design decisions:**

- **FAISS IndexFlatIP** with L2-normalized vectors for cosine similarity — no approximate search overhead at this scale
- **tiktoken-based chunking** with configurable overlap to maintain context across chunk boundaries
- **MD5 deduplication** — same file uploaded twice won't create duplicate vectors
- **Batched embedding** — processes 100 texts per API call to minimize latency
- **Source citation** — every response includes scored source chunks so users can verify claims

## Quick start

### Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Create .env with your OpenAI key
echo "OPENAI_API_KEY=sk-..." > .env

uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

### Docker

```bash
docker compose up --build
```

## API

| Method   | Endpoint                 | Description              |
|----------|--------------------------|--------------------------|
| `POST`   | `/documents/upload`      | Upload a document        |
| `POST`   | `/query`                 | Ask a question           |
| `GET`    | `/documents`             | List all documents       |
| `DELETE` | `/documents/{doc_id}`    | Remove a document        |
| `GET`    | `/health`                | System health check      |

### Query example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?", "top_k": 5}'
```

Response:

```json
{
  "answer": "According to the document [Source 1], the main findings...",
  "sources": [
    {
      "index": 1,
      "doc_id": "a1b2c3d4e5f6",
      "score": 0.9234,
      "preview": "The study found that..."
    }
  ],
  "confidence": 0.9234,
  "model": "gpt-4o-mini",
  "tokens_used": 847
}
```

## Testing

```bash
cd backend
pip install pytest
python -m pytest tests/ -v
```

## Stack

| Layer     | Technology                                           |
|-----------|------------------------------------------------------|
| Frontend  | React 18, TypeScript, Tailwind CSS, Lucide, Vite     |
| Backend   | Python 3.11, FastAPI, Pydantic v2                    |
| AI/ML     | OpenAI GPT-4o-mini, text-embedding-3-small, FAISS    |
| Parsers   | PyPDF2, python-docx, tiktoken                        |
| Infra     | Docker, Nginx, GitHub Actions CI                     |

## License

MIT
