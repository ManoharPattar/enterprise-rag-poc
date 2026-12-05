# Enterprise Hybrid RAG & Text-to-SQL Bot (with Governance & Evaluation)

A hybrid Retrieval-Augmented Generation (RAG) and Text-to-SQL application supporting **multiple tables/spreadsheets**, **multiple PDFs**, and **multiple web pages**, backed by:
- **Ingestion & Vector Store (`ingestion/`):** Python, `pandas`, `PyMuPDFLoader`, `WebBaseLoader`, `SentenceTransformer` (`all-MiniLM-L6-v2`), SQLite, and `sqlite-vec`
- **Backend API & Governance (`ingestion/main.py`):** FastAPI, `sqlglot` AST SQL validation, role-based access control (RBAC), read-only SQLite connections (`?mode=ro`), prompt-injection fencing, audit logging, and Groq (`openai/gpt-oss-20b`)
- **Frontend Gateway (`gateway/`):** Next.js (`app/` router) proxy forwarding verified roles to FastAPI
- **Evaluation:** `pytest` governance/regression tests and `ragas` evaluation metrics

---

## Project Structure

```text
C:\PES\captionProjecte\
├── .venv/                           # Root Python virtual environment (if activated from root)
└── enterprise-rag-poc/
    ├── data/
    │   ├── rag_database.sqlite      # SQLite DB (tables, user_docs, vec_user_docs, table_registry, audit_logs)
    │   ├── Superstore Dataset.xlsx
    │   └── wnr854t_setup_manual.pdf
    ├── gateway/
    │   ├── app/                     # Next.js App Router pages & API routes
    │   ├── public/
    │   ├── .env.local               # GROQ_API_KEY=...
    │   ├── package.json
    │   ├── next.config.ts
    │   ├── tsconfig.json
    │   └── README.md
    ├── ingestion/
    │   ├── venv/                    # Ingestion/Python virtual environment
    │   ├── .env.local               # Environment variables (if loaded from ingestion)
    │   ├── config.py                # Multi-table, multi-PDF, and multi-web source definitions (optional/recommended)
    │   ├── ingest.py                # Multi-source ingestion, metadata tagging, vector indexing & schema setup
    │   ├── main.py                  # FastAPI /chat endpoint with governance & background evaluation
    │   ├── test_governance_and_eval.py
    │   └── eval_ragas.py
    ├── .gitignore
    └── requirements.txt
```

---

## Prerequisites

1. **Python 3.10+** and **Node.js 18+**
2. **Groq API Key** configured in `.env.local` (`enterprise-rag-poc/gateway/.env.local` and/or `enterprise-rag-poc/ingestion/.env.local`):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

---

## 1. Install Dependencies

### Python Environment
Activate your virtual environment (for example `ingestion\venv` or root `.venv`) and install dependencies:

```powershell
# Example using ingestion\venv from enterprise-rag-poc\ingestion
cd enterprise-rag-poc\ingestion
.\venv\Scripts\Activate.ps1

pip install -r ..\requirements.txt
pip install fastapi uvicorn python-dotenv groq sentence-transformers sqlite-vec pandas openpyxl langchain-community langchain-text-splitters pymupdf beautifulsoup4 sqlglot pytest ragas langchain-groq langchain-huggingface datasets
```

### Frontend (`gateway/`)
```powershell
cd enterprise-rag-poc\gateway
npm install
```

---

## 2. Configure Multiple Sources (Tables, PDFs, Web URLs)

Manage your data sources in `config.py` (or directly in `ingest.py`) so you can add multiple datasets without restricting to a single table, PDF, or webpage:

- **`tables`**: Load CSV/Excel files (such as `Superstore Dataset.xlsx`) into SQLite tables and register `allowed_roles`, `restricted_columns`, and `description` in `table_registry`.
- **`pdfs`**: Load multiple PDFs (such as `wnr854t_setup_manual.pdf`), chunk text, attach `source`, `source_type="pdf"`, and `allowed_roles`, and store 384-dimensional embeddings (`all-MiniLM-L6-v2`) in `vec_user_docs`.
- **`web_urls`**: Scrape multiple URLs, chunk text, attach `source`, `source_type="web"`, and `allowed_roles`, and store embeddings in `vec_user_docs`.

---

## 3. Run the Application

Run each step across separate terminals with your Python virtual environment active:

### Step A: Build / Rebuild the Database (`ingestion/ingest.py`)
```powershell
cd enterprise-rag-poc\ingestion
python ingest.py
```
*Verification:* Confirm `enterprise-rag-poc\data\rag_database.sqlite` is updated and console logs show registered tables, chunks, and vector inserts.

### Step B: Start the FastAPI Backend (`ingestion/main.py`)
```powershell
cd enterprise-rag-poc\ingestion
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
*Verification:* Open `http://127.0.0.1:8000/docs` to verify Swagger UI loads and `/chat` is available.

### Step C: Start the Next.js Gateway (`gateway/`)
```powershell
cd enterprise-rag-poc\gateway
npm run dev
```
*Verification:* Open `http://localhost:3000` and send a query to verify end-to-end routing.

---

## 4. Test Governance, Audit Logs & Ragas Evaluation

### A. Run Governance & Golden Dataset Tests
With FastAPI running on port `8000`:

```powershell
cd enterprise-rag-poc\ingestion
pytest test_governance_and_eval.py -v
```

### B. Inspect Audit Logs in SQLite
```powershell
python -c "import sqlite3; conn=sqlite3.connect('../data/rag_database.sqlite'); print(conn.execute('SELECT request_id, user_role, route, guardrail_blocked, grounded_score, latency_ms FROM audit_logs ORDER BY timestamp DESC LIMIT 10').fetchall())"
```

### C. Run Ragas Evaluation
With FastAPI running on port `8000`:

```powershell
cd enterprise-rag-poc\ingestion
python eval_ragas.py
```
*Verification:* Check `enterprise-rag-poc\data\ragas_eval_report.csv` for evaluation metrics across your test cases.

---

## Troubleshooting Quick Checks

- **Path Resolution:** Resolve `rag_database.sqlite` relative to `__file__` (`os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "rag_database.sqlite"))`) in both `ingest.py` and `main.py`.
- **`.env.local` Location:** Ensure `load_dotenv` points to the `.env.local` file containing `GROQ_API_KEY` (`../gateway/.env.local` or `.env.local` inside `ingestion/`).
- **CORS:** Ensure `allow_origins=["http://localhost:3000"]` in `ingestion/main.py` matches your Next.js dev server URL.