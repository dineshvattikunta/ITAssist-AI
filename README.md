# 🤖 IT Support AI Assistant

A production-ready AI-powered IT support system combining **RAG**, **Memento memory**, **Firecrawl**, and a **local Ollama LLM** to provide structured, improving troubleshooting guidance.

---

## 🏗 Architecture

```
User Issue
    │
    ▼
┌──────────────────────────────────────────┐
│              FastAPI Backend              │
│                                          │
│  /query ──► RAG (FAISS)                  │
│         ──► Memento Memory               │
│         ──► Firecrawl (if weak match)    │
│         ──► Ollama LLM (llama3)          │
│         ◄── Structured JSON Response     │
│                                          │
│  /feedback ──► Update Memento Memory     │
│  /memory   ──► CRUD memory store         │
│  /logs     ──► View knowledge base       │
│  /health   ──► System status             │
│  /metrics  ──► Runtime statistics        │
└──────────────────────────────────────────┘
    │
    ▼
React Frontend (5 pages)
```

---

## 📁 Project Structure

```
it-support-ai/
├── backend/
│   ├── main.py              # FastAPI app, middleware, metrics
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── routes/
│   │   ├── query.py         # Main orchestration pipeline
│   │   ├── feedback.py      # Feedback → memory update
│   │   ├── memory.py        # CRUD for Memento store
│   │   ├── logs.py          # Log viewer with RAG search
│   │   └── health.py        # Component health checks
│   ├── rag/
│   │   └── store.py         # FAISS vector store + embeddings
│   ├── memory/
│   │   └── memento.py       # Memento memory system
│   ├── firecrawl/
│   │   └── client.py        # External web retrieval
│   └── ollama/
│       └── llm.py           # LLM prompt builder + caller
├── frontend/
│   └── index.html           # Full React SPA (no build needed)
├── db/
│   ├── logs.json            # Knowledge base (auto-seeded)
│   ├── memory.json          # Memento store (auto-created)
│   └── vector_store/        # FAISS index files
└── docker-compose.yml
```

---

## 🚀 Quick Start

### Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | |
| Ollama | latest | https://ollama.ai |
| Node.js | optional | Only if you want npm scripts |

---

### 1. Install & Start Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve                    # start the daemon
ollama pull llama3              # download the model (~4GB)
```

---

### 2. Backend Setup

```bash
cd it-support-ai/backend

# Create virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Set Firecrawl API key for external retrieval
export FIRECRAWL_API_KEY=fc-2d38d59ec8fc4486bc919569c8ac65ea

# Start the server
uvicorn main:app --reload --port 8000
```

The backend will:
- Auto-seed `db/logs.json` with 10 IT log entries on first run
- Build a FAISS vector index from those logs
- Pre-populate Memento memory with 3 example successful fixes
- Start serving on http://localhost:8000

---

### 3. Frontend

Open `frontend/index.html` directly in your browser — **no build step needed**.

```bash
# macOS
open frontend/index.html

# Linux
xdg-open frontend/index.html

# Or serve it:
cd frontend && python -m http.server 3000
# Then visit http://localhost:3000
```

---

### 4. Docker (Full Stack)

```bash
# Start everything
docker compose up --build

# Frontend → http://localhost:3000
# Backend  → http://localhost:8000
# API docs → http://localhost:8000/docs
```

---

## 🌐 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Submit issue, get structured fix |
| `POST` | `/feedback` | Submit success/failure feedback |
| `GET`  | `/memory` | List all stored fixes |
| `POST` | `/memory` | Add a fix manually |
| `PATCH`| `/memory/{id}` | Update a memory entry |
| `DELETE`| `/memory/{id}` | Delete a memory entry |
| `GET`  | `/logs` | List knowledge base logs |
| `GET`  | `/logs?search=vpn` | RAG-search logs |
| `GET`  | `/health` | System health check |
| `GET`  | `/metrics` | Runtime performance metrics |

### Example `/query` Request

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"issue": "VPN connection times out", "use_firecrawl": true}'
```

### Example Response

```json
{
  "causes": ["DNS resolution failure", "UDP port 1194 blocked"],
  "steps": [
    {"step": 1, "action": "Run ipconfig /flushdns", "expected_result": "DNS cache cleared"},
    {"step": 2, "action": "Check firewall for UDP 1194", "expected_result": "Port visible in rules"}
  ],
  "summary": "VPN timeout caused by DNS or firewall issues.",
  "confidence": 0.87,
  "sources": ["Memento Memory", "Internal Logs (RAG)"],
  "llm_latency_ms": 3420,
  "retrieval_latency_ms": 45,
  "total_latency_ms": 3465
}
```

---

## ⚙️ Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Model to use (mistral also works) |
| `FIRECRAWL_API_KEY` | _(empty)_ | Get from firecrawl.dev |

---

## 🧠 How the Memory System Works

1. **User submits an issue** → pipeline runs
2. **User clicks "Fixed It"** → issue + solution saved to `db/memory.json`
3. **Same issue asked again** → memory entry retrieved first (ranked by `success_count`)
4. **Memory deduplication** → if >90% similar to existing entry, increments `success_count` instead of creating new entry
5. **Embeddings** → all entries embedded with `all-MiniLM-L6-v2` for semantic search

---

## 🔧 Adding Knowledge

Drop new entries into `db/logs.json` and restart the backend (the FAISS index is rebuilt on startup):

```json
{
  "id": "log-011",
  "title": "Short description",
  "description": "Detailed description of the issue.",
  "solution": "Step-by-step solution.",
  "tags": ["tag1", "tag2"],
  "severity": "high"
}
```

---

## 🔁 System Workflow

```
User Issue
    │
    ├─► RAG (FAISS) ──────────────────┐
    │                                 │
    ├─► Memento Memory ───────────────┤
    │                                 │
    └─► Firecrawl (if score < 0.55) ──┤
                                      │
                                 Combined Context
                                      │
                                      ▼
                               Ollama (llama3)
                                      │
                                      ▼
                            Structured JSON Response
                                      │
                               ┌──────┴──────┐
                             Fixed?        Not Fixed?
                               │
                           Store in Memory
                           (success_count++)
```

---

## 📊 Frontend Pages

| Page | Description |
|------|-------------|
| **Query** | Submit issues, view structured diagnosis with causes + steps |
| **Memory** | Memento dashboard — view, add, delete stored fixes ranked by success |
| **Logs** | Knowledge base viewer with semantic search |
| **Monitoring** | API latency, LLM timing, component health |

---

## 🧪 Running Without Ollama

The backend **gracefully degrades** if Ollama is not running:
- RAG and Memory retrieval still work
- A rule-based fallback extracts steps from retrieved context
- Confidence score is set to 0.3 to indicate uncertainty
- The frontend will show retrieved context even without LLM synthesis

---

## 🛠 Extending

- **Swap FAISS → Chroma**: Replace `rag/store.py` with `chromadb` client
- **Add authentication**: FastAPI `Depends` with JWT
- **Slack integration**: POST to Slack webhook on feedback
- **Prometheus metrics**: Expose `/metrics` in OpenMetrics format
- **Fine-tuning feedback loop**: Export `memory.json` as training data
