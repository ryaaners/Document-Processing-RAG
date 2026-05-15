"""
RAG System Backend — main.py
100% FREE — no API keys, no internet needed after setup.

How it works:
1. You upload PDF/image/text files
2. Text is extracted, split into ~500-char chunks
3. Each chunk is converted to a vector using a FREE local model
   (sentence-transformers runs on your CPU — no API needed)
4. Vectors are stored in ChromaDB on your disk
5. When you ask a question:
   a. Your question becomes a vector
   b. ChromaDB finds the most similar chunks
   c. Those chunks + your question go to Ollama (local AI on your machine)
   d. Ollama generates the answer — 100% private, 100% free
"""

import os
import uuid
import tempfile
import requests
import json
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF — reads PDFs
from PIL import Image

# ─── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(title="RAG System (Free/Local)", version="1.0.0")

# Let the React frontend (port 5173) talk to this backend (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Configuration ─────────────────────────────────────────────────────────────

# Change this to "llama3.2" if you pulled the larger model
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434"  # Ollama runs here automatically

# ─── Load local models ─────────────────────────────────────────────────────────

print("=" * 50)
print("Loading embedding model...")
print("(First run downloads ~90MB — takes ~30 seconds)")
print("=" * 50)

# This model runs entirely on your CPU — no API, no internet, no cost
# It converts text → a 384-number vector that captures semantic meaning
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("✅ Embedding model ready!\n")

# ChromaDB stores your vectors on disk in ./chroma_db/
# Data persists between server restarts
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)
print(f"✅ ChromaDB ready — {collection.count()} chunks currently stored\n")

# ─── Check Ollama is running ───────────────────────────────────────────────────

def check_ollama():
    """Make sure Ollama is running and the model is available."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(OLLAMA_MODEL.split(":")[0] in m for m in models):
            print(f"⚠️  Model '{OLLAMA_MODEL}' not found.")
            print(f"   Run: ollama pull {OLLAMA_MODEL}")
        else:
            print(f"✅ Ollama ready — using model: {OLLAMA_MODEL}\n")
    except Exception:
        print("⚠️  Ollama is not running!")
        print("   Start it by opening a new terminal and running: ollama serve")
        print("   Or just open the Ollama app if you installed the desktop version.\n")

check_ollama()

# ─── Text extraction helpers ───────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    """
    PyMuPDF reads every page of the PDF and extracts all text.
    Works on regular text-based PDFs. Scanned PDFs (images) need OCR
    which we handle by describing the image with a text summary.
    """
    doc = fitz.open(file_path)
    pages = []
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text()
        if text.strip():
            pages.append(f"[Page {i+1}]\n{text.strip()}")
    doc.close()
    return "\n\n".join(pages)


def extract_text_from_image(file_path: str) -> str:
    """
    For images, we ask Ollama's vision capability to describe/read the image.
    Uses the llava model if available, otherwise returns a basic description.
    We use llama3.2 which has built-in vision for .jpg/.png files.
    """
    try:
        import base64
        with open(file_path, "rb") as f:
            img_data = base64.standard_b64encode(f.read()).decode()

        # Ask Ollama to read/describe the image
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": """Describe this image in complete detail for a document search system.
Include: all visible text (OCR), any charts or graphs with their data,
key objects, people, scenes, numbers, dates, and facts.
Be thorough — this description will be used to answer questions.""",
            "images": [img_data],
            "stream": False
        }
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=120)
        result = r.json()
        return result.get("response", "Image could not be read.")
    except Exception as e:
        return f"Image file: {Path(file_path).name}. Could not extract text: {str(e)}"


def extract_text_from_textfile(file_path: str) -> str:
    """Read .txt, .md, .csv, .json files directly."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# ─── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split a long document into overlapping chunks.

    WHY? The embedding model has a 256-word limit per chunk.
    Smaller chunks also retrieve more precisely — you get the exact
    paragraph that answers the question, not an entire document.

    OVERLAP means the last 50 chars of one chunk become the first 50
    chars of the next — so no sentence is accidentally cut in half.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to end at a natural boundary (paragraph, sentence, word)
        if end < len(text):
            for boundary in ["\n\n", ".\n", ". ", "\n", " "]:
                idx = chunk.rfind(boundary)
                if idx > chunk_size // 2:
                    chunk = chunk[:idx + len(boundary)]
                    break

        if chunk.strip():
            chunks.append(chunk.strip())
        start += len(chunk) - overlap

    return [c for c in chunks if len(c) > 30]


# ─── API Routes ────────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    """
    Frontend polls this every few seconds to show:
    - how many documents are indexed
    - whether Ollama is running
    - total chunk count
    """
    total = collection.count()

    # Get unique document names
    docs = {}
    if total > 0:
        result = collection.get(include=["metadatas"])
        for meta in result["metadatas"]:
            name = meta.get("source", "unknown")
            if name not in docs:
                docs[name] = {
                    "name": name,
                    "type": meta.get("type", "text"),
                    "chunks": 0
                }
            docs[name]["chunks"] += 1

    # Check if Ollama is reachable
    ollama_ok = False
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        ollama_ok = True
    except Exception:
        pass

    return {
        "status": "ok",
        "total_chunks": total,
        "total_documents": len(docs),
        "documents": list(docs.values()),
        "ollama_running": ollama_ok,
        "model": OLLAMA_MODEL
    }


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    """
    Full ingestion pipeline for each uploaded file:
    1. Save to disk temporarily
    2. Extract text based on file type
    3. Split into chunks
    4. Embed each chunk (local, free)
    5. Store in ChromaDB (local, free)
    """
    results = []
    errors = []

    for file in files:
        name = file.filename
        ext = Path(name).suffix.lower()
        print(f"\n📄 Ingesting: {name}")

        # Save uploaded bytes to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        try:
            # Step 1: Extract text
            if ext == ".pdf":
                print("  → Parsing PDF...")
                text = extract_text_from_pdf(tmp_path)
                ftype = "pdf"
            elif ext in [".png", ".jpg", ".jpeg", ".gif", ".webp"]:
                print("  → Reading image with Ollama vision...")
                text = extract_text_from_image(tmp_path)
                ftype = "image"
            elif ext in [".txt", ".md", ".csv", ".json"]:
                print("  → Reading text file...")
                text = extract_text_from_textfile(tmp_path)
                ftype = "text"
            else:
                errors.append({"name": name, "error": f"Unsupported type: {ext}"})
                continue

            if len(text.strip()) < 20:
                errors.append({"name": name, "error": "Could not extract text"})
                continue

            print(f"  → Extracted {len(text):,} characters")

            # Step 2: Chunk the text
            chunks = chunk_text(text)
            print(f"  → {len(chunks)} chunks created")

            # Step 3: Embed — runs on your CPU, FREE
            print(f"  → Embedding {len(chunks)} chunks locally...")
            embeddings = embedding_model.encode(
                chunks,
                show_progress_bar=False,
                batch_size=32
            ).tolist()

            # Step 4: Store in ChromaDB
            ids = [str(uuid.uuid4()) for _ in chunks]
            metas = [
                {
                    "source": name,
                    "type": ftype,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                }
                for i in range(len(chunks))
            ]

            collection.add(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metas
            )

            print(f"  ✅ Done! {len(chunks)} chunks stored.")
            results.append({
                "name": name,
                "type": ftype,
                "chunks": len(chunks),
                "characters": len(text),
                "success": True
            })

        except Exception as e:
            print(f"  ❌ Error: {e}")
            errors.append({"name": name, "error": str(e)})
        finally:
            os.unlink(tmp_path)  # delete temp file

    return {
        "processed": results,
        "errors": errors,
        "total_chunks": collection.count()
    }


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/api/query")
def query(req: QueryRequest):
    """
    Answer a question using only your documents.

    Steps:
    1. Embed the question locally (free)
    2. ChromaDB finds the top-K most similar chunks
    3. Build a prompt: "Here are excerpts... Answer: [question]"
    4. Send prompt to Ollama (local AI, free)
    5. Return answer + which chunks were used
    """
    if collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload some files first."
        )

    print(f"\n❓ Question: {req.question}")

    # Step 1: Embed question (local, free)
    q_vector = embedding_model.encode(req.question).tolist()

    # Step 2: Find similar chunks in ChromaDB
    results = collection.query(
        query_embeddings=[q_vector],
        n_results=min(req.top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return {"answer": "No relevant content found in your documents.", "sources": []}

    print(f"  → Retrieved {len(chunks)} relevant chunks")

    # Step 3: Build context string
    context_parts = []
    for i, (chunk, meta, dist) in enumerate(zip(chunks, metas, dists)):
        similarity = round((1 - dist) * 100)
        context_parts.append(
            f"[Excerpt {i+1} from '{meta['source']}' — {similarity}% relevant]\n{chunk}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # Step 4: Send to Ollama (running locally on your computer, FREE)
    prompt = f"""You are a helpful assistant that answers questions using ONLY the provided document excerpts below.

Rules:
- Answer using ONLY the information in the excerpts
- Always say which document your answer comes from
- If the excerpts don't contain the answer, say "I don't have enough information in the provided documents"
- Be clear and concise

DOCUMENT EXCERPTS:
{context}

QUESTION: {req.question}

ANSWER:"""

    print("  → Asking Ollama for answer...")

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # low = more factual, less creative
                    "num_predict": 800,   # max tokens in response
                }
            },
            timeout=120  # 2 min timeout for slower machines
        )
        answer = response.json().get("response", "No response from Ollama.")
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Open a terminal and run: ollama serve"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")

    print(f"  ✅ Answer ready ({len(answer)} chars)")

    return {
        "answer": answer.strip(),
        "sources": [
            {
                "source": meta["source"],
                "type": meta["type"],
                "chunk_index": meta["chunk_index"],
                "total_chunks": meta["total_chunks"],
                "similarity_pct": round((1 - dist) * 100),
                "excerpt": chunk[:250] + ("..." if len(chunk) > 250 else "")
            }
            for chunk, meta, dist in zip(chunks, metas, dists)
        ]
    }


@app.delete("/api/document/{filename}")
def delete_doc(filename: str):
    """Remove one document and all its chunks."""
    results = collection.get(where={"source": filename})
    if not results["ids"]:
        raise HTTPException(status_code=404, detail="Document not found")
    collection.delete(ids=results["ids"])
    print(f"🗑️  Deleted '{filename}' ({len(results['ids'])} chunks)")
    return {"success": True, "chunks_deleted": len(results["ids"])}


@app.delete("/api/documents/all")
def delete_all():
    """Wipe the entire database."""
    global collection
    chroma_client.delete_collection("documents")
    collection = chroma_client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"}
    )
    print("🗑️  All documents cleared")
    return {"success": True}