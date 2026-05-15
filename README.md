# Local RAG System

A document Q&A system that runs entirely on your computer. Upload PDFs, images, or text files and ask questions about them. No API keys, no subscriptions, nothing leaves your machine.

Built with Python, React, ChromaDB, and Ollama.

---

## What you need

- [Python 3.11](https://www.python.org/downloads/)
- [Node.js](https://nodejs.org) (LTS version)
- [Ollama](https://ollama.com/download)
- [VS Code](https://code.visualstudio.com) (or any editor)

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/rag-system.git
cd rag-system
```

**2. Pull the AI model**
```bash
ollama pull llama3.2:3b
```
This downloads ~2 GB once. After that it runs offline.

**3. Install backend dependencies**
```bash
cd backend
pip install -r requirements.txt
```

**4. Install frontend dependencies**
```bash
cd ../frontend
npm install
```

---

## Running it

You need three terminals open at the same time.

**Terminal 1 — Ollama**
```bash
ollama serve
```

**Terminal 2 — Backend**
```bash
cd backend
uvicorn main:app --reload --port 8000
```

**Terminal 3 — Frontend**
```bash
cd frontend
npm run dev
```

Then open **http://localhost:5173** in your browser.

---

## How to use it

1. Drop a PDF, image, or text file onto the left panel
2. Wait for the "Indexed" confirmation
3. Ask a question in the chat box
4. The answer will cite which document it pulled from

---

## How it works

1. Uploaded files get their text extracted (PyMuPDF for PDFs, Ollama vision for images)
2. Text is split into overlapping 500-character chunks
3. Each chunk is converted to a vector using `sentence-transformers` — runs locally
4. Vectors are stored in ChromaDB on your disk
5. When you ask a question, your question becomes a vector too
6. ChromaDB finds the chunks most similar to your question
7. Those chunks + your question go to Ollama, which writes the answer

---

## File types supported

- `.pdf`
- `.png` `.jpg` `.jpeg` `.webp` `.gif`
- `.txt` `.md` `.csv` `.json`

---

## Troubleshooting

**Ollama badge shows red** — run `ollama serve` in a terminal and leave it open

**Answers are slow** — normal for local AI, usually 5–30 seconds depending on your hardware. Use `llama3.2:1b` if you have 8 GB RAM or less.

**pip install fails** — try `pip3` instead of `pip`

**Wrong model error** — run `ollama list` to see what you have, then update `OLLAMA_MODEL` at the top of `backend/main.py`

**Port already in use** — change `--port 8000` to `--port 8001` and update the `API` URL in `frontend/src/App.jsx`

---

## Stack

| Layer | Tool |
|---|---|
| LLM | Ollama + Llama 3.2 |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB |
| Backend | FastAPI + Python |
| Frontend | React + Vite |
| PDF parsing | PyMuPDF |
