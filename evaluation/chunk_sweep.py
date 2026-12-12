#!/usr/bin/env python3
"""
Chunk-size sensitivity (paper section 5.7). Re-chunks the handbook PDF at several sizes, embeds it in a
throw-away in-memory sqlite-vec index, and measures retrieval quality with the same golden questions.
Does NOT touch rag_database.sqlite and needs no API key.

  python evaluation/chunk_sweep.py
  python evaluation/chunk_sweep.py --sizes 200 500 1000 --k 5

Caveat to state in the paper: a hit means ALL expected keywords occur in ONE retrieved chunk, which slightly
favours larger chunks; 'mean context chars' shows what that costs (more text sent to the LLM per query).
"""
import argparse
import json
import re
import sqlite3
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import sqlite_vec
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
norm = lambda t: re.sub(r"\s+", " ", t.replace("\u2019", "'")).lower()

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[200, 350, 500, 800, 1200])
ap.add_argument("--k", type=int, default=5)
args = ap.parse_args()

items = [i for i in json.load(open(Path(__file__).parent / "golden_set.json", encoding="utf-8")) if i["type"] == "doc"]
model = SentenceTransformer("all-MiniLM-L6-v2")
docs = PyMuPDFLoader(str(ROOT / "data" / "Employee-Handbook.pdf")).load()
q_emb = {i["id"]: sqlite_vec.serialize_float32(model.encode(i["question"])) for i in items}

print(f"{'chunk':>6} {'overlap':>7} {'#chunks':>8} {'MRR':>6} {'Hit@1':>6} {'Hit@'+str(args.k):>6} {'ctx chars':>10}")
for size in args.sizes:
    overlap = max(10, size // 10)  # original system: 500 / 50
    chunks = [c.page_content for c in RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_documents(docs)]
    embs = model.encode(chunks, batch_size=64)

    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True); sqlite_vec.load(conn); conn.enable_load_extension(False)
    conn.execute("CREATE TABLE d(id INTEGER PRIMARY KEY, content TEXT)")
    conn.execute("CREATE VIRTUAL TABLE v USING vec0(embedding float[384])")
    for i, (c, e) in enumerate(zip(chunks, embs), 1):
        conn.execute("INSERT INTO d VALUES (?,?)", (i, c))
        conn.execute("INSERT INTO v(rowid, embedding) VALUES (?,?)", (i, sqlite_vec.serialize_float32(e)))

    ranks, ctx = [], []
    for it in items:
        res = [r[0] for r in conn.execute(
            "SELECT d.content FROM v JOIN d ON d.id=v.rowid WHERE v.embedding MATCH ? AND v.k=? ORDER BY v.distance",
            [q_emb[it["id"]], args.k])]
        ctx.append(sum(len(r) for r in res))
        ranks.append(next((i for i, c in enumerate(res, 1) if all(norm(k) in norm(c) for k in it["expected_keywords"])), None))
    n = len(ranks)
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"{size:>6} {overlap:>7} {len(chunks):>8} {mrr:>6.3f} {sum(r == 1 for r in ranks)/n:>6.0%} "
          f"{sum(r is not None for r in ranks)/n:>6.0%} {sum(ctx)/n:>10.0f}")
