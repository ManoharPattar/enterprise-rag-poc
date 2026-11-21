import sqlite3
import sqlite_vec
import pandas as pd
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import warnings
warnings.filterwarnings("ignore")
import os

os.environ["USER_AGENT"] = "EnterpriseRAG/1.0"
# 1. Load the open-source embedding model (384 dimensions)
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2') 

# 2. Connect to SQLite and load the vector extension
conn = sqlite3.connect("../data/rag_database.sqlite")
conn.enable_load_extension(True)
sqlite_vec.load(conn)
cursor = conn.cursor()

# --- Process Admin Structured Data ---
print("Ingesting structured CSV data...")
df = pd.read_csv("../data/IBM_HR_Attrition_Enhanced.csv") 
df.to_sql("admin_sales", conn, if_exists="replace", index=False) 

# --- Setup Vector Tables ---
print("Setting up vector tables...")
cursor.execute("DROP TABLE IF EXISTS user_docs")
cursor.execute("DROP TABLE IF EXISTS vec_user_docs")

cursor.execute("""
    CREATE TABLE user_docs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT,
        source TEXT
    )
""")

cursor.execute("""
    CREATE VIRTUAL TABLE vec_user_docs USING vec0(
        embedding float[384]
    )
""")

# --- Load Unstructured Data (PDF + Web) ---
print("Extracting text from PDF...")
pdf_loader = PyMuPDFLoader("../data/Employee-Handbook.pdf")
pdf_docs = pdf_loader.load()

print("Scraping text from Websites...")
# You can add as many URLs to this list as you want
web_loader = WebBaseLoader(["https://en.wikipedia.org/wiki/Infinite_context"]) 
web_docs = web_loader.load()

# Combine both data sources
all_docs = pdf_docs + web_docs

# Split into chunks
print("Chunking unstructured data...")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)

# --- Embed and Save ---
print("Generating embeddings and saving to database...")
for chunk in chunks:
    content = chunk.page_content
    # Metadata tracks if it came from the PDF or the Web
    source = chunk.metadata.get("source", "unknown") 
    
    cursor.execute("INSERT INTO user_docs (content, source) VALUES (?, ?)", (content, source))
    doc_id = cursor.lastrowid 
    
    embedding = model.encode(content)
    
    cursor.execute(
        "INSERT INTO vec_user_docs(rowid, embedding) VALUES (?, ?)",
        (doc_id, sqlite_vec.serialize_float32(embedding))
    )

conn.commit()
conn.close()
print("Success! Database rebuilt with PDF and Web vectors.")