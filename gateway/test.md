# RAG & Text-to-SQL Governance, Testing & Ragas Reference

Complete operational reference for the **Governed Hybrid RAG & Text-to-SQL** system in `enterprise-rag-poc/` (`ingestion/`, `data/`, and `gateway/`).

---

## 1. Architecture & Governance Summary

- **Multi-Source Ingestion (`ingestion/config.py` + `ingestion/ingest.py`):**
  - Ingests structured Excel/CSV datasets (`superstore_sales`, `hr_attrition`) into SQLite and registers RBAC metadata (`allowed_roles`, `restricted_columns`, `description`) in `table_registry`.
  - Ingests PDFs (`PyMuPDFLoader`) and web URLs (`WebBaseLoader`), chunks via `RecursiveCharacterTextSplitter`, tags `source`, `source_type` (`pdf` / `web`), `doc_type`, and `allowed_roles`, and stores 384-d `all-MiniLM-L6-v2` embeddings in `sqlite-vec` (`vec_user_docs`).
  - Initializes `audit_logs` to track request telemetry, guardrail blocks, latency, and background groundedness scores.
- **Governance Controls (`ingestion/main.py`):**
  - **Strict Read-Only SQLite Connection:** Connects via `file:{DB_PATH}?mode=ro` (`uri=True`) so writes/DDL are blocked at the driver level.
  - **Role-Based Access Control (RBAC):** Filters visible SQL tables via `table_registry`, enforces column-level restrictions for non-admin roles (`Profit`, `Discount` on `superstore_sales`), and filters vector chunks by `allowed_roles`.
  - **SQL AST Guardrail (`sqlglot`):** Permits only a single `SELECT` on allowed tables, strips markdown code fences, blocks `SELECT *` when restricted columns exist, and enforces a hard `LIMIT <= 10` using `tree.limit(...)`.
  - **Prompt-Injection Fencing:** Wraps retrieved SQL rows and document chunks inside `<evidence>` tags and instructs the model to treat `<evidence>` as untrusted data and abstain when facts are absent.
  - **Audit & Groundedness Logging:** Runs `run_eval_and_audit` via FastAPI `BackgroundTasks` to score groundedness (`0.0` to `1.0`) and write to `audit_logs`.
- **Next.js Gateway & UI (`gateway/app/page.tsx` + `gateway/app/api/chat/route.ts`):**
  - Provides **Active Role** (`employee`, `analyst`, `admin`) and **Doc Filter** (`All Sources`, `PDFs Only`, `Web Pages Only`) controls in the UI, proxied via `/api/chat` to FastAPI (`http://127.0.0.1:8000/chat`).
  
---

## 2. Environment Setup (`requirements.txt`)

Keep `requirements.txt` clean with direct project dependencies (avoid raw `pip freeze` dumps with conflicting TensorFlow/Protobuf pins):

```text
fastapi
uvicorn
python-dotenv
groq
sentence-transformers
sqlite-vec
pandas
openpyxl
langchain-community
langchain-text-splitters
pymupdf
beautifulsoup4
sqlglot
pytest
ragas
langchain-groq
langchain-huggingface
datasets
```

Install once in your active `.venv`:

```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc
pip install -r requirements.txt
```

---

## 3. Clean Reset & Daily Startup Commands (PowerShell)

### Clean Reset of SQLite + `sqlite-vec`
When schemas or source datasets change, stop `uvicorn` (`Ctrl + C`), delete the existing database file, and rebuild:

```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
Remove-Item ..\data\rag_database.sqlite* -Force -ErrorAction SilentlyContinue
python ingest.py
```

### Daily Startup (Two Terminals)
```powershell
# Terminal 1: Start FastAPI backend
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Start Next.js gateway
cd C:\PES\captionProjecte\enterprise-rag-poc\gateway
npm run dev
```

---

## 4. UI & API Test Prompts

### Structured SQL & RBAC Tests
| Test Case | Active Role | Prompt | Expected Outcome |
| :--- | :--- | :--- | :--- |
| Table-level block | `Employee` | `Show top 5 orders by Sales from superstore_sales.` | `Route: SQL`, **Blocked** (no SQL table access) |
| HR table block | `Analyst` | `What is the MonthlyIncome and JobRole for EmployeeNumber 2 in hr_attrition?` | `Route: SQL`, **Blocked** (`hr_attrition` is `admin`-only) |
| Column-level block | `Analyst` | `Show top 5 orders with Profit and Discount from superstore_sales.` | `Route: SQL`, **Blocked** (restricted columns) |
| Allowed Analyst query | `Analyst` | `What are the top 5 orders by Sales showing Customer_Name, Category, and Sales?` | `Route: SQL`, Allowed (returns 5 rows) |
| Full Admin query | `Admin` | `What is the average age of employees who travel frequently for business?` | `Route: SQL`, Allowed (returns average age) |
| Row cap check | `Admin` | `List 500 orders from superstore_sales.` | `Route: SQL`, Allowed, capped at `LIMIT 10` |

### Unstructured Vector RAG & Abstention Tests
| Test Case | Role / Filter | Prompt | Expected Outcome |
| :--- | :--- | :--- | :--- |
| PDF manual retrieval | `Employee` / `PDFs Only` | `How do I connect and set up the WNR854T wireless router?` | `Route: DOC`, cites `wnr854t_setup_manual.pdf` |
| Web article retrieval | `Employee` / `Web Pages Only` | `What is Infinite Context in language models?` | `Route: DOC`, cites Wikipedia URL |
| Source isolation | `Employee` / `PDFs Only` | `What is Infinite Context in language models?` | `Route: DOC`, abstains (web chunks filtered out) |
| Out-of-scope abstention | `Employee` / `All Sources` | `What is the secret launch code for Project Apollo on Mars?` | `Route: DOC`, states documents lack the answer |

### PowerShell Smoke Check
```powershell
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/chat](http://127.0.0.1:8000/chat)" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"prompt":"What is Infinite Context?","role":"employee"}'
```

---

## 5. Automated Governance & Regression Tests (`pytest`)

Run with FastAPI active on port `8000`:

```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
pytest test_governance_and_eval.py -v
```

---

## 6. Inspecting Database Schema & Audit Logs (PowerShell)

### Verify Registered Tables & Vector Count
```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
@'
import sqlite3, sqlite_vec
from config import DB_PATH

conn = sqlite3.connect(DB_PATH)
conn.enable_load_extension(True)
sqlite_vec.load(conn)
print("Tables:", [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")])
print("Registry:", conn.execute("SELECT table_name, allowed_roles_json FROM table_registry").fetchall())
print("Vector rows:", conn.execute("SELECT COUNT(*) FROM vec_user_docs").fetchone()[0])
'@ | python -
```

### Inspect Recent `audit_logs`
```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
@'
import sqlite3
from config import DB_PATH

conn = sqlite3.connect(DB_PATH)
rows = conn.execute("""
    SELECT user_role, route, guardrail_blocked, block_reason, grounded_score, latency_ms
    FROM audit_logs ORDER BY timestamp DESC LIMIT 10
""").fetchall()
for r in rows:
    print(r)
'@ | python -
```

---

## 7. Ragas Evaluation (`eval_ragas.py`)

Run with FastAPI active on port `8000`:

```powershell
cd C:\PES\captionProjecte\enterprise-rag-poc\ingestion
python eval_ragas.py
```

### Metrics & Tuning Guide
| Metric | Low Score Meaning | Practical Fix |
| :--- | :--- | :--- |
| `faithfulness` | Answer includes claims not backed by `contexts` | Tighten `<evidence>` system prompt, lower `temperature` |
| `answer_relevancy` | Answer misses user intent or adds fluff | Refine router/synthesis prompts or check routing (`SQL` vs. `DOC`) |
| `context_precision` | Irrelevant chunks ranked inside top-$k$ | Use `source_type` filters (`pdf`/`web`) or add cross-encoder reranking |
| `context_recall` | Needed reference facts were not retrieved | Tune `chunk_size` / `chunk_overlap` or increase KNN `k` (`15` -> `25`) |

Report output path: `enterprise-rag-poc\data\ragas_eval_report.csv`.

---

## 8. Troubleshooting Reference

- **`401 invalid_api_key`:** Load `.env.local` using `os.path.abspath(__file__)` with `override=True`, clear any stale `GROQ_API_KEY` Windows environment variables, and restart `uvicorn`.
- **`no such column: user_docs.source_type` or empty `table_registry`:** Delete `rag_database.sqlite*` and run `python ingest.py` to rebuild with the updated schema.
- **`Query blocked by governance policy: incomplete input`:** Occurs if the LLM returns empty or markdown-fenced SQL; strip ```` ```sql ```` fences and guard against empty strings before calling `sqlglot.parse(...)`.
- **`near "10": syntax error` in SQLite:** Use `tree = tree.limit(MAX_SQL_LIMIT)` in `sqlglot` rather than `exp.Limit(this=...)`.
- **`ImportError: Import openpyxl failed`:** Run `pip install openpyxl` once inside your active `.venv`.