import os
import re
import json
import sqlite3
import warnings
from datetime import datetime, timezone

import pandas as pd
import sqlite_vec
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DB_PATH, SOURCES_CONFIG

warnings.filterwarnings("ignore")
os.environ["USER_AGENT"] = "EnterpriseRAG/1.0"


def sanitize_table_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name).lower()


def extract_sectioned_html(raw_html_or_text: str, fallback_url: str) -> list[tuple[str, str, str]]:
    """
    Return list of (page_title, section_heading, section_text) tuples
    with boilerplate removed and headings paired to their following content.
    """
    if "<html" not in raw_html_or_text.lower() and "<div" not in raw_html_or_text.lower():
        cleaned = re.sub(r"\s+", " ", raw_html_or_text).strip()
        return [(fallback_url, "General", cleaned)] if cleaned else []

    soup = BeautifulSoup(raw_html_or_text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else fallback_url
    root = soup.find("main") or soup.find("article") or soup.body or soup

    sections: list[tuple[str, str, list[str]]] = []
    current_heading = title
    current_lines: list[str] = []

    def flush_section():
        text = "\n".join(line for line in current_lines if line).strip()
        if len(text) >= 30:
            sections.append((title, current_heading, text))

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        # Skip nested blocks whose children will be visited directly
        if el.name in {"p", "li"} and el.find(["h1", "h2", "h3", "h4"]):
            continue
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if not txt:
            continue

        if el.name in {"h1", "h2", "h3", "h4"}:
            flush_section()
            current_heading = txt
            current_lines = []
        else:
            current_lines.append(txt)

    flush_section()

    if not sections:
        fallback_text = re.sub(r"\s+", " ", root.get_text(" ", strip=True)).strip()
        if len(fallback_text) >= 30:
            return [(title, title, fallback_text)]

    return [(t, h, body) for t, h, body in sections]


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

    # 2. Ingest Structured Tables (CSV & Excel)
    now = datetime.now(timezone.utc).isoformat()
    for tbl in SOURCES_CONFIG["tables"]:
        file_path = tbl["file_path"]
        if not os.path.exists(file_path):
            print(f"[SKIP] Table file not found: {file_path}")
            continue

        table_name = sanitize_table_name(tbl["table_name"])
        sheet_name = tbl.get("sheet_name", 0)
        print(f"Ingesting table '{table_name}' from {os.path.basename(file_path)}...")

        if file_path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(file_path, sheet_name=sheet_name)
        else:
            df = pd.read_csv(file_path)

        df = df.dropna(how="all")
        df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip()) for c in df.columns]
        restricted_cols = [
            re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip())
            for c in tbl.get("restricted_columns", [])
        ]

        df.to_sql(table_name, conn, if_exists="replace", index=False)

        col_preview = ", ".join(df.columns[:12])
        sheet_note = f" [sheet: {sheet_name}]" if file_path.lower().endswith((".xlsx", ".xls")) else ""
        enriched_desc = f"{tbl.get('description', '')}{sheet_note} | Columns: {col_preview}".strip()

        cursor.execute(
            """
            INSERT OR REPLACE INTO table_registry
            (table_name, description, allowed_roles_json, restricted_columns_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                table_name,
                enriched_desc,
                json.dumps(tbl.get("allowed_roles", ["admin"])),
                json.dumps(restricted_cols),
                now,
            ),
        )

    # 3. Reset & Rebuild Vector + FTS5 Tables
    print("Setting up vector and FTS5 tables...")
    cursor.execute("DROP TABLE IF EXISTS user_docs")
    cursor.execute("DROP TABLE IF EXISTS vec_user_docs")
    cursor.execute("DROP TABLE IF EXISTS user_docs_fts")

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

    cursor.execute("""
        CREATE VIRTUAL TABLE user_docs_fts USING fts5(
            content,
            source,
            content='user_docs',
            content_rowid='id'
        )
    """)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    all_records = []

    # 4. Load PDFs
    for pdf_cfg in SOURCES_CONFIG["pdfs"]:
        pdf_path = pdf_cfg["path"]
        if not os.path.exists(pdf_path):
            print(f"[SKIP] PDF not found: {pdf_path}")
            continue
        print(f"Extracting PDF: {os.path.basename(pdf_path)}...")
        pdf_docs = PyMuPDFLoader(pdf_path).load()
        source_name = os.path.basename(pdf_path)
        for chunk in splitter.split_documents(pdf_docs):
            body = re.sub(r"\s+", " ", chunk.page_content).strip()
            if len(body) < 40:
                continue
            page_num = chunk.metadata.get("page", "")
            prefix = f"[{source_name}" + (f" | p.{page_num + 1}" if isinstance(page_num, int) else "") + "] "
            all_records.append({
                "content": prefix + body,
                "source": source_name,
                "source_type": "pdf",
                "doc_type": pdf_cfg.get("doc_type", "general"),
                "allowed_roles": pdf_cfg.get("allowed_roles", ["employee", "admin"]),
            })

    # 5. Scrape Web URLs (Section-Aware)
    for web_cfg in SOURCES_CONFIG["web_urls"]:
        url = web_cfg["url"]
        print(f"Scraping Web URL: {url}...")
        try:
            web_docs = WebBaseLoader([url]).load()
            for doc in web_docs:
                raw_html = doc.metadata.get("raw_html") or doc.page_content
                sections = extract_sectioned_html(raw_html, url)
                for page_title, section_heading, section_text in sections:
                    for chunk_text in splitter.split_text(section_text):
                        body = re.sub(r"\s+", " ", chunk_text).strip()
                        if len(body) < 40:
                            continue
                        enriched_content = f"[{page_title} > {section_heading}] {body}"
                        all_records.append({
                            "content": enriched_content,
                            "source": url,
                            "source_type": "web",
                            "doc_type": web_cfg.get("doc_type", "reference"),
                            "allowed_roles": web_cfg.get("allowed_roles", ["employee", "admin"]),
                        })
        except Exception as e:
            print(f"[WARN] Failed scraping {url}: {e}")

    # 6. Batch Embed & Store in SQLite + sqlite-vec + FTS5
    print(f"Generating embeddings for {len(all_records)} chunks...")
    texts = [r["content"] for r in all_records]
    embeddings = (
        model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        if texts
        else []
    )

    for rec, emb in zip(all_records, embeddings):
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
        cursor.execute(
            "INSERT INTO vec_user_docs(rowid, embedding) VALUES (?, ?)",
            (doc_id, sqlite_vec.serialize_float32(emb)),
        )
        cursor.execute(
            "INSERT INTO user_docs_fts(rowid, content, source) VALUES (?, ?, ?)",
            (doc_id, rec["content"], rec["source"]),
        )

    conn.commit()
    conn.close()
    print("Success! Section-aware vector + FTS5 database built.")


if __name__ == "__main__":
    run_ingestion()