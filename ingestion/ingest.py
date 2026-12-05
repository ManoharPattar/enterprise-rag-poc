import os
import re
import json
import sqlite3
import warnings
from datetime import datetime, timezone

import pandas as pd
import sqlite_vec
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DB_PATH, SOURCES_CONFIG

warnings.filterwarnings("ignore")
os.environ["USER_AGENT"] = "EnterpriseRAG/1.0"


def sanitize_table_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name).lower()


def run_ingestion():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    cursor = conn.cursor()

    # 1. Governance & Registry Tables
    cursor.execute("DROP TABLE IF EXISTS table_registry")
    cursor.execute("""
        CREATE TABLE table_registry (
            table_name TEXT PRIMARY KEY,
            description TEXT,
            allowed_roles_json TEXT,
            restricted_columns_json TEXT,
            updated_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            request_id TEXT PRIMARY KEY,
            timestamp TEXT,
            user_role TEXT,
            route TEXT,
            generated_sql TEXT,
            retrieved_sources TEXT,
            guardrail_blocked INTEGER DEFAULT 0,
            block_reason TEXT,
            grounded_score REAL,
            latency_ms INTEGER
        )
    """)

    # 2. Ingest Multiple Structured Tables (CSV & Excel)
    now = datetime.now(timezone.utc).isoformat()
    for tbl in SOURCES_CONFIG["tables"]:
        file_path = tbl["file_path"]
        if not os.path.exists(file_path):
            print(f"[SKIP] Table file not found: {file_path}")
            continue

        table_name = sanitize_table_name(tbl["table_name"])
        print(f"Ingesting table '{table_name}' from {os.path.basename(file_path)}...")

        if file_path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(file_path, sheet_name=tbl.get("sheet_name", 0))
        else:
            df = pd.read_csv(file_path)

        # Clean column names so SQLite & SQL generation have zero space/symbol issues
        df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip()) for c in df.columns]
        restricted_cols = [
            re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip())
            for c in tbl.get("restricted_columns", [])
        ]

        df.to_sql(table_name, conn, if_exists="replace", index=False)
        cursor.execute(
            """
            INSERT OR REPLACE INTO table_registry
            (table_name, description, allowed_roles_json, restricted_columns_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                table_name,
                tbl.get("description", ""),
                json.dumps(tbl.get("allowed_roles", ["admin"])),
                json.dumps(restricted_cols),
                now,
            ),
        )

    # 3. Reset & Rebuild Unstructured Vector Store
    print("Setting up vector tables...")
    cursor.execute("DROP TABLE IF EXISTS user_docs")
    cursor.execute("DROP TABLE IF EXISTS vec_user_docs")

    cursor.execute("""
        CREATE TABLE user_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            source TEXT,
            source_type TEXT,
            doc_type TEXT,
            allowed_roles_json TEXT,
            ingested_at TEXT
        )
    """)

    cursor.execute("""
        CREATE VIRTUAL TABLE vec_user_docs USING vec0(
            embedding float[384]
        )
    """)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    all_records = []

    # 4. Load Multiple PDFs
    for pdf_cfg in SOURCES_CONFIG["pdfs"]:
        pdf_path = pdf_cfg["path"]
        if not os.path.exists(pdf_path):
            print(f"[SKIP] PDF not found: {pdf_path}")
            continue
        print(f"Extracting PDF: {os.path.basename(pdf_path)}...")
        pdf_docs = PyMuPDFLoader(pdf_path).load()
        for chunk in splitter.split_documents(pdf_docs):
            all_records.append({
                "content": chunk.page_content,
                "source": os.path.basename(pdf_path),
                "source_type": "pdf",
                "doc_type": pdf_cfg.get("doc_type", "general"),
                "allowed_roles": pdf_cfg.get("allowed_roles", ["employee", "admin"]),
            })

    # 5. Scrape Multiple Web URLs
    for web_cfg in SOURCES_CONFIG["web_urls"]:
        url = web_cfg["url"]
        print(f"Scraping Web URL: {url}...")
        try:
            web_docs = WebBaseLoader([url]).load()
            for chunk in splitter.split_documents(web_docs):
                # Collapse excessive whitespace from HTML scraping
                clean_text = re.sub(r"\s+", " ", chunk.page_content).strip()
                if len(clean_text) < 40:
                    continue
                all_records.append({
                    "content": clean_text,
                    "source": url,
                    "source_type": "web",
                    "doc_type": web_cfg.get("doc_type", "reference"),
                    "allowed_roles": web_cfg.get("allowed_roles", ["employee", "admin"]),
                })
        except Exception as e:
            print(f"[WARN] Failed scraping {url}: {e}")

    # 6. Generate Embeddings & Persist
    print(f"Generating embeddings for {len(all_records)} chunks...")
    for rec in all_records:
        cursor.execute(
            """
            INSERT INTO user_docs (content, source, source_type, doc_type, allowed_roles_json, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rec["content"],
                rec["source"],
                rec["source_type"],
                rec["doc_type"],
                json.dumps(rec["allowed_roles"]),
                now,
            ),
        )
        doc_id = cursor.lastrowid
        embedding = model.encode(rec["content"])
        cursor.execute(
            "INSERT INTO vec_user_docs(rowid, embedding) VALUES (?, ?)",
            (doc_id, sqlite_vec.serialize_float32(embedding)),
        )

    conn.commit()
    conn.close()
    print("Success! Multi-source database built with governance metadata.")


if __name__ == "__main__":
    run_ingestion()