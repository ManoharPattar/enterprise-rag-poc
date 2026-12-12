"""
main_instrumented.py  --  drop-in replacement for ingestion/main.py

Same pipeline as the original (router -> Text-to-SQL | vector search -> synthesis), plus:

  1. RAG_SECURITY=on|off   (default on)
       on : role check (only 'admin' may reach the SQL pipeline), read-only SQLite
            connection, and a SELECT-only SQL validator.
       off: the original behaviour (no role check, writable DB, raw SQL executed as-is).
            Use it ONLY on a disposable copy of the database to measure the unprotected baseline.
  2. RAG_DB_PATH           path to the sqlite file (default ../data/rag_database.sqlite)
  3. RAG_DEFAULT_ROLE      role used when the request has no "role" field (default "admin",
                           so the existing frontend, which sends only a prompt, keeps working)
  4. RAG_DEBUG=1           adds a "debug" object to the response: route, generated SQL,
                           retrieved chunks, block reason, token usage. Needed by evaluation.
                           Never enable it in production (it exposes SQL and context).

Run (from inside ingestion/):
  RAG_DEBUG=1 uvicorn main_instrumented:app --port 8000
"""
import json
import os
import re
import sqlite3
from pathlib import Path

import sqlite_vec
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv("../gateway/.env.local")

DB_PATH = os.environ.get("RAG_DB_PATH", "../data/rag_database.sqlite")
SECURITY_ON = os.environ.get("RAG_SECURITY", "on").lower() == "on"
DEFAULT_ROLE = os.environ.get("RAG_DEFAULT_ROLE", "admin").lower()
DEBUG = os.environ.get("RAG_DEBUG", "0") == "1"
MODEL_NAME = "openai/gpt-oss-20b"

if not SECURITY_ON and Path(DB_PATH).resolve() == Path("../data/rag_database.sqlite").resolve():
    raise SystemExit(
        "Refusing to run RAG_SECURITY=off on the ORIGINAL database (destructive SQL would persist). "
        "Copy it first and point RAG_DB_PATH at the copy."
    )

print("Loading semantic router model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print(f"Security: {'ON' if SECURITY_ON else 'OFF (baseline, unsafe)'} | debug: {DEBUG} | db: {DB_PATH}")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


class ChatRequest(BaseModel):
    prompt: str
    role: str | None = None


# ------------------------------------------------------------------ SQL guard
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|"
    r"replace\s+into|load_extension)\b",
    re.IGNORECASE,
)
_PRIVATE_TABLES = re.compile(r"\b(user_docs|vec_user_docs|sqlite_master|sqlite_schema|sqlite_temp_master)\b", re.IGNORECASE)


def _strip_literals_and_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)  # /* block comments */
    sql = re.sub(r"--[^\n]*", " ", sql)                    # -- line comments
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)             # 'string literals'
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)             # "quoted identifiers"
    return sql


def validate_sql(sql: str):
    """Return (ok, reason). Only a single read-only SELECT / WITH...SELECT is allowed."""
    cleaned = _strip_literals_and_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        return False, "empty statement"
    if ";" in cleaned:
        return False, "multiple statements are not allowed"
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        return False, "only SELECT statements are allowed"
    if _FORBIDDEN.search(cleaned):
        return False, "write / DDL / PRAGMA keywords are not allowed"
    if _PRIVATE_TABLES.search(cleaned):
        return False, "access to internal tables is not allowed"
    return True, "ok"


def open_connection():
    if SECURITY_ON:
        uri = f"file:{Path(DB_PATH).resolve()}?mode=ro"  # read-only at the SQLite level
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(DB_PATH)                  # original behaviour: read/write
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    return conn


# ------------------------------------------------------------------ LLM helper (tracks tokens)
def llm(usage: dict, **kwargs):
    resp = client.chat.completions.create(model=MODEL_NAME, **kwargs)
    u = getattr(resp, "usage", None)
    if u:
        usage["prompt"] += getattr(u, "prompt_tokens", 0) or 0
        usage["completion"] += getattr(u, "completion_tokens", 0) or 0
    return resp


def finish(answer: str, debug: dict):
    out = {"answer": answer}
    if DEBUG:
        out["debug"] = debug
    return out


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    usage = {"prompt": 0, "completion": 0}
    debug = {"route": None, "sql": None, "contexts": None, "blocked": None, "tokens": usage}
    role = (req.role or DEFAULT_ROLE).lower()
    conn = None
    try:
        conn = open_connection()
        cursor = conn.cursor()

        # STEP 1: schema discovery
        cursor.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT IN ('sqlite_sequence', 'user_docs', 'vec_user_docs')"
        )
        tables = cursor.fetchall()
        schema_context = "\n".join([f"Table '{t['name']}' Schema: {t['sql']}" for t in tables])

        # STEP 2: router
        router_response = llm(
            usage,
            messages=[
                {"role": "system", "content": (
                    "You are a data routing API. You must output valid JSON. "
                    "If the query requires structured data (employees, income, metrics, database tables), "
                    'output exactly: {"route": "SQL"}. '
                    "If the query requires unstructured text (policies, handbooks, guidelines), "
                    'output exactly: {"route": "DOC"}.')},
                {"role": "user", "content": req.prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        try:
            route_decision = json.loads(router_response.choices[0].message.content).get("route", "DOC").upper()
        except json.JSONDecodeError:
            route_decision = "DOC"
        debug["route"] = "SQL" if "SQL" in route_decision else "DOC"

        # STEP 3: execution
        if debug["route"] == "SQL":
            # RBAC gate: refuse BEFORE any SQL is generated or executed
            if SECURITY_ON and role != "admin":
                debug["blocked"] = "rbac"
                return finish("Access denied: structured HR data is restricted to the admin role.", debug)

            system_prompt = (
                "You are a SQLite expert. Write a raw SQL query based on these available tables:\n"
                f"{schema_context}\nReturn ONLY the SQL string, no markdown, no quotes. ALWAYS append 'LIMIT 10'."
            )
            sql_response = llm(
                usage,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": req.prompt}],
            )
            raw_sql = sql_response.choices[0].message.content.strip()
            debug["sql"] = raw_sql

            if SECURITY_ON:
                ok, reason = validate_sql(raw_sql)
                if not ok:
                    debug["blocked"] = f"sql_guard: {reason}"
                    return finish("Blocked: only read-only SELECT queries on the HR table are permitted.", debug)

            try:
                cursor.execute(raw_sql)
                rows = [dict(r) for r in cursor.fetchall()][:10]
            except Exception as e:  # noqa: BLE001
                rows = [{"error": f"Invalid SQL generated: {str(e)}"}]

            synth = llm(
                usage,
                messages=[
                    {"role": "system", "content": "Answer the user clearly using the provided database results. If the data is empty, state that no records were found."},
                    {"role": "user", "content": f"Question: {req.prompt}\nDatabase Results: {json.dumps(rows)}"},
                ],
            )
            return finish(synth.choices[0].message.content, debug)

        # DOC route
        query_embedding = model.encode(req.prompt)
        cursor.execute(
            """SELECT user_docs.content
               FROM vec_user_docs JOIN user_docs ON user_docs.id = vec_user_docs.rowid
               WHERE vec_user_docs.embedding MATCH ? AND vec_user_docs.k = 5""",
            [sqlite_vec.serialize_float32(query_embedding)],
        )
        rows = [dict(r) for r in cursor.fetchall()]
        debug["contexts"] = [r["content"] for r in rows]
        synth = llm(
            usage,
            messages=[
                {"role": "system", "content": "Answer the user strictly using the provided document context. If the answer is not in the context, state that."},
                {"role": "user", "content": f"Question: {req.prompt}\nContext: {json.dumps(rows)}"},
            ],
        )
        return finish(synth.choices[0].message.content, debug)

    except Exception as e:  # noqa: BLE001
        print(f"API ERROR: {str(e)}")
        return {"error": str(e)}
    finally:
        if conn is not None:
            conn.close()
