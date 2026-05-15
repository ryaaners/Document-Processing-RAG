import { useState, useEffect, useRef } from "react";

const API = "http://localhost:8000/api";

export default function App() {
  const [messages, setMessages] = useState([{
    role: "assistant",
    content: "Welcome! Upload your documents on the left, then ask me anything about them. Everything runs on your computer — no internet needed, no cost."
  }]);
  const [input, setInput] = useState("");
  const [thinking, setThinking] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [connected, setConnected] = useState(null);
  const [ollamaRunning, setOllamaRunning] = useState(null);
  const [model, setModel] = useState("");
  const bottomRef = useRef();
  const inputRef = useRef();
  const fileRef = useRef();

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, thinking]);

  useEffect(() => {
    fetchStatus();
    const id = setInterval(fetchStatus, 6000);
    return () => clearInterval(id);
  }, []);

  const fetchStatus = async () => {
    try {
      const res = await fetch(`${API}/status`);
      const d = await res.json();
      setConnected(true);
      setDocuments(d.documents || []);
      setTotalChunks(d.total_chunks || 0);
      setOllamaRunning(d.ollama_running);
      setModel(d.model || "");
    } catch { setConnected(false); }
  };

  const handleUpload = async (files) => {
    if (!files.length) return;
    setUploading(true);
    const fd = new FormData();
    Array.from(files).forEach(f => fd.append("files", f));
    try {
      const res = await fetch(`${API}/upload`, { method: "POST", body: fd });
      const d = await res.json();
      await fetchStatus();
      if (d.processed?.length) {
        setMessages(prev => [...prev, {
          role: "assistant",
          content: `✅ Indexed ${d.processed.length} file${d.processed.length > 1 ? "s" : ""}:\n` +
            d.processed.map(p => `• ${p.name} → ${p.chunks} chunks (${(p.characters/1000).toFixed(1)}k chars)`).join("\n") +
            "\n\nAsk me anything about them!"
        }]);
      }
      if (d.errors?.length) {
        setMessages(prev => [...prev, {
          role: "assistant",
          content: `⚠️ Some files failed:\n` + d.errors.map(e => `• ${e.name}: ${e.error}`).join("\n")
        }]);
      }
    } catch {
      setMessages(prev => [...prev, { role: "assistant", content: "❌ Upload failed. Is the backend running? (Step 8)" }]);
    } finally { setUploading(false); }
  };

  const handleQuery = async () => {
    const q = input.trim();
    if (!q || thinking) return;
    setInput("");
    setMessages(prev => [...prev, { role: "user", content: q }]);
    setThinking(true);
    try {
      const res = await fetch(`${API}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: 5 })
      });
      const d = await res.json();
      if (!res.ok) throw new Error(d.detail || "Query failed");
      setMessages(prev => [...prev, { role: "assistant", content: d.answer, sources: d.sources }]);
    } catch (e) {
      setMessages(prev => [...prev, { role: "assistant", content: `❌ Error: ${e.message}` }]);
    } finally {
      setThinking(false);
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  };

  const handleDelete = async (name) => {
    await fetch(`${API}/document/${encodeURIComponent(name)}`, { method: "DELETE" });
    await fetchStatus();
    setMessages(prev => [...prev, { role: "assistant", content: `🗑️ Removed "${name}" from the index.` }]);
  };

  const handleClearAll = async () => {
    if (!confirm("Clear all documents?")) return;
    await fetch(`${API}/documents/all`, { method: "DELETE" });
    await fetchStatus();
    setMessages([{ role: "assistant", content: "All cleared. Upload new documents to start." }]);
  };

  const typeIcon = (type) => type === "pdf" ? "📄" : type === "image" ? "🖼️" : "📝";

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sb-header">
          <div className="logo">🧠 RAG (Free)</div>
          <div className="badges">
            <span className={`badge ${connected ? "green" : "red"}`}>
              {connected ? "Backend ✓" : "Backend ✗"}
            </span>
            <span className={`badge ${ollamaRunning ? "green" : "red"}`}>
              {ollamaRunning ? "Ollama ✓" : "Ollama ✗"}
            </span>
          </div>
        </div>

        {model && <div className="model-tag">Model: {model}</div>}

        <div className="stats">
          <span><b>{documents.length}</b> docs</span>
          <span><b>{totalChunks}</b> chunks</span>
        </div>

        <div
          className={`drop ${uploading ? "uploading" : ""}`}
          onClick={() => !uploading && fileRef.current.click()}
          onDragOver={e => e.preventDefault()}
          onDrop={e => { e.preventDefault(); handleUpload(e.dataTransfer.files); }}
        >
          <input ref={fileRef} type="file" multiple accept=".pdf,.png,.jpg,.jpeg,.txt,.md,.csv,.json" style={{display:"none"}} onChange={e => handleUpload(e.target.files)} />
          <div className="drop-icon">{uploading ? "⏳" : "📂"}</div>
          <div className="drop-label">{uploading ? "Processing…" : "Drop files or click"}</div>
          <div className="drop-sub">PDF · PNG · JPG · TXT · MD · CSV</div>
        </div>

        {!ollamaRunning && (
          <div className="warning">
            ⚠️ Ollama not running.<br/>
            Open a new terminal and run:<br/>
            <code>ollama serve</code>
          </div>
        )}

        <div className="doc-header">
          <span>Indexed Documents</span>
          {documents.length > 0 && <button className="clear-all" onClick={handleClearAll}>Clear all</button>}
        </div>

        <div className="doc-list">
          {documents.length === 0
            ? <div className="no-docs">No documents yet</div>
            : documents.map(doc => (
              <div key={doc.name} className="doc-row">
                <span className="doc-icon">{typeIcon(doc.type)}</span>
                <div className="doc-info">
                  <div className="doc-name" title={doc.name}>{doc.name}</div>
                  <div className="doc-meta">{doc.chunks} chunks</div>
                </div>
                <button className="del" onClick={() => handleDelete(doc.name)}>✕</button>
              </div>
            ))
          }
        </div>

        <div className="how">
          <b>How it works (all free):</b>
          <div>① Upload → text extracted</div>
          <div>② Chunks embedded locally</div>
          <div>③ Stored in ChromaDB on disk</div>
          <div>④ Question → search → Ollama answers</div>
        </div>
      </aside>

      <main className="chat">
        <div className="chat-top">
          <b>Document Q&A — 100% Local</b>
          <span className="sub">
            {documents.length > 0
              ? `${documents.length} doc${documents.length > 1 ? "s" : ""} · ${totalChunks} chunks · ${model}`
              : "Upload documents to begin"}
          </span>
        </div>

        <div className="msgs">
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              <div className="bubble">{m.content}</div>
              {m.sources?.length > 0 && (
                <details className="sources">
                  <summary>📎 {m.sources.length} source{m.sources.length > 1 ? "s" : ""} used</summary>
                  {m.sources.map((s, j) => (
                    <div key={j} className="src-card">
                      <div className="src-head">
                        <span>{typeIcon(s.type)} <b>{s.source}</b></span>
                        <span className="pct">{s.similarity_pct}% match</span>
                      </div>
                      <div className="src-excerpt">"{s.excerpt}"</div>
                    </div>
                  ))}
                </details>
              )}
            </div>
          ))}
          {thinking && (
            <div className="msg assistant">
              <div className="bubble thinking"><span/><span/><span/><span className="thinking-label">Ollama is thinking…</span></div>
            </div>
          )}
          <div ref={bottomRef}/>
        </div>

        <div className="input-row">
          <textarea
            ref={inputRef}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleQuery(); }}}
            placeholder={documents.length === 0 ? "Upload documents first…" : "Ask anything about your documents…"}
            disabled={thinking || documents.length === 0}
            rows={1}
          />
          <button onClick={handleQuery} disabled={!input.trim() || thinking || documents.length === 0}>Send</button>
        </div>
        <div className="hint">Enter to send · Shift+Enter for new line · Answers come from your documents only</div>
      </main>
    </div>
  );
}