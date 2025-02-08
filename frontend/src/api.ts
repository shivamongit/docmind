const BASE = '/api'

export interface Document {
  doc_id: string
  metadata: { filename: string; size_bytes: number; char_count: number }
  chunk_count: number
}

export interface Source {
  index: number
  doc_id: string
  chunk_index: number
  score: number
  preview: string
  metadata: Record<string, unknown>
}

export interface QueryResult {
  answer: string
  sources: Source[]
  confidence: number
  model: string
  tokens_used: number
}

export interface UploadResult {
  doc_id: string
  filename: string
  chunks_created: number
  char_count: number
}

export async function uploadDocument(file: File): Promise<UploadResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/documents/upload`, { method: 'POST', body: form })
  if (!res.ok) throw new Error((await res.json()).detail || 'Upload failed')
  return res.json()
}

export async function queryDocuments(question: string, topK = 5): Promise<QueryResult> {
  const res = await fetch(`${BASE}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: topK }),
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Query failed')
  return res.json()
}

export async function listDocuments(): Promise<{ documents: Document[]; total_chunks: number }> {
  const res = await fetch(`${BASE}/documents`)
  return res.json()
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE}/documents/${docId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error('Delete failed')
}

export async function healthCheck(): Promise<Record<string, unknown>> {
  const res = await fetch(`${BASE}/health`)
  return res.json()
}
