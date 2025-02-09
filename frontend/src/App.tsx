import { useState, useRef, useEffect } from 'react'
import { Upload, Send, FileText, Trash2, Loader2, BookOpen, Zap, ChevronDown, ChevronUp } from 'lucide-react'
import { uploadDocument, queryDocuments, listDocuments, deleteDocument, type Document, type QueryResult } from './api'

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: QueryResult['sources']
  confidence?: number
  tokens?: number
}

export default function App() {
  const [docs, setDocs] = useState<Document[]>([])
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [uploading, setUploading] = useState(false)
  const [querying, setQuerying] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [expandedSources, setExpandedSources] = useState<Record<number, boolean>>({})
  const fileRef = useRef<HTMLInputElement>(null)
  const chatEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    refreshDocs()
  }, [])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function refreshDocs() {
    try {
      const data = await listDocuments()
      setDocs(data.documents)
    } catch {}
  }

  async function handleUpload(files: FileList | null) {
    if (!files?.length) return
    setUploading(true)
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file)
      }
      await refreshDocs()
    } catch (err: any) {
      alert(err.message)
    } finally {
      setUploading(false)
    }
  }

  async function handleQuery() {
    const q = input.trim()
    if (!q || querying) return
    setInput('')
    setMessages((prev) => [...prev, { role: 'user', content: q }])
    setQuerying(true)
    try {
      const result = await queryDocuments(q)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: result.answer,
          sources: result.sources,
          confidence: result.confidence,
          tokens: result.tokens_used,
        },
      ])
    } catch (err: any) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: `Error: ${err.message}` },
      ])
    } finally {
      setQuerying(false)
    }
  }

  async function handleDelete(docId: string) {
    try {
      await deleteDocument(docId)
      await refreshDocs()
    } catch {}
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault()
    setDragOver(false)
    handleUpload(e.dataTransfer.files)
  }

  function toggleSources(idx: number) {
    setExpandedSources((prev) => ({ ...prev, [idx]: !prev[idx] }))
  }

  return (
    <div className="flex h-screen">
      {/* Sidebar */}
      <aside className="w-72 border-r border-zinc-800 bg-zinc-900 flex flex-col">
        <div className="p-4 border-b border-zinc-800">
          <h1 className="text-lg font-semibold flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-blue-400" />
            docmind
          </h1>
          <p className="text-xs text-zinc-500 mt-1">RAG Document Intelligence</p>
        </div>

        <div className="p-4">
          <div
            className={`border-2 border-dashed rounded-lg p-4 text-center cursor-pointer transition-colors ${
              dragOver ? 'border-blue-400 bg-blue-400/10' : 'border-zinc-700 hover:border-zinc-500'
            }`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileRef.current?.click()}
          >
            {uploading ? (
              <Loader2 className="w-6 h-6 mx-auto animate-spin text-blue-400" />
            ) : (
              <Upload className="w-6 h-6 mx-auto text-zinc-500" />
            )}
            <p className="text-xs text-zinc-500 mt-2">
              {uploading ? 'Processing...' : 'Drop files or click to upload'}
            </p>
            <p className="text-xs text-zinc-600 mt-1">PDF, DOCX, TXT, MD</p>
          </div>
          <input
            ref={fileRef}
            type="file"
            className="hidden"
            accept=".pdf,.docx,.txt,.md"
            multiple
            onChange={(e) => handleUpload(e.target.files)}
          />
        </div>

        <div className="flex-1 overflow-y-auto px-4">
          <p className="text-xs text-zinc-600 uppercase tracking-wider mb-2">
            Documents ({docs.length})
          </p>
          {docs.map((doc) => (
            <div
              key={doc.doc_id}
              className="flex items-center justify-between py-2 px-2 rounded hover:bg-zinc-800 group"
            >
              <div className="flex items-center gap-2 min-w-0">
                <FileText className="w-4 h-4 text-zinc-500 shrink-0" />
                <div className="min-w-0">
                  <p className="text-sm truncate">{doc.metadata.filename}</p>
                  <p className="text-xs text-zinc-600">{doc.chunk_count} chunks</p>
                </div>
              </div>
              <button
                onClick={() => handleDelete(doc.doc_id)}
                className="opacity-0 group-hover:opacity-100 p-1 hover:text-red-400 transition-all"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
          {docs.length === 0 && (
            <p className="text-xs text-zinc-600 text-center py-4">No documents yet</p>
          )}
        </div>

        <div className="p-4 border-t border-zinc-800 text-xs text-zinc-600">
          FAISS · OpenAI · FastAPI
        </div>
      </aside>

      {/* Main Chat */}
      <main className="flex-1 flex flex-col bg-zinc-950">
        {messages.length === 0 ? (
          <div className="flex-1 flex items-center justify-center">
            <div className="text-center max-w-md">
              <Zap className="w-10 h-10 mx-auto text-blue-400 mb-4" />
              <h2 className="text-xl font-semibold mb-2">Ask your documents anything</h2>
              <p className="text-sm text-zinc-500">
                Upload PDFs, DOCX, or text files. docmind chunks, embeds, and indexes them
                with FAISS. Then ask questions and get cited answers powered by GPT.
              </p>
              <div className="flex gap-2 justify-center mt-6 flex-wrap">
                {[
                  'Summarize the key findings',
                  'What are the main risks mentioned?',
                  'Compare section 3 and section 7',
                ].map((q) => (
                  <button
                    key={q}
                    onClick={() => { setInput(q); }}
                    className="text-xs px-3 py-1.5 rounded-full border border-zinc-700 hover:border-zinc-500 text-zinc-400 hover:text-zinc-200 transition-colors"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto p-6 space-y-6">
            {messages.map((msg, i) => (
              <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div
                  className={`max-w-2xl rounded-xl px-4 py-3 ${
                    msg.role === 'user'
                      ? 'bg-blue-600 text-white'
                      : 'bg-zinc-800 text-zinc-200'
                  }`}
                >
                  <p className="text-sm whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-3 border-t border-zinc-700 pt-2">
                      <button
                        onClick={() => toggleSources(i)}
                        className="flex items-center gap-1 text-xs text-zinc-400 hover:text-zinc-200"
                      >
                        {expandedSources[i] ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                        {msg.sources.length} sources · confidence {((msg.confidence || 0) * 100).toFixed(0)}%
                        {msg.tokens ? ` · ${msg.tokens} tokens` : ''}
                      </button>
                      {expandedSources[i] && (
                        <div className="mt-2 space-y-2">
                          {msg.sources.map((src) => (
                            <div key={src.index} className="bg-zinc-900 rounded p-2">
                              <div className="flex items-center justify-between mb-1">
                                <span className="text-xs font-medium text-blue-400">
                                  Source {src.index}
                                </span>
                                <span className="text-xs text-zinc-500">
                                  {(src.score * 100).toFixed(1)}% match
                                </span>
                              </div>
                              <p className="text-xs text-zinc-400 leading-relaxed">{src.preview}</p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {querying && (
              <div className="flex justify-start">
                <div className="bg-zinc-800 rounded-xl px-4 py-3">
                  <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
        )}

        {/* Input */}
        <div className="p-4 border-t border-zinc-800">
          <form
            onSubmit={(e) => { e.preventDefault(); handleQuery() }}
            className="flex gap-2 max-w-3xl mx-auto"
          >
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask a question about your documents..."
              className="flex-1 bg-zinc-800 border border-zinc-700 rounded-lg px-4 py-2.5 text-sm focus:outline-none focus:border-blue-500 placeholder:text-zinc-600"
              disabled={querying}
            />
            <button
              type="submit"
              disabled={!input.trim() || querying}
              className="bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed px-4 rounded-lg transition-colors"
            >
              <Send className="w-4 h-4" />
            </button>
          </form>
        </div>
      </main>
    </div>
  )
}
