from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlite3
import sqlite_vec
import os
import json
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv("../gateway/.env.local")

# Load embedding model into memory
print("Loading semantic router model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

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

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    try:
        # Connect to DB and enable vector search
        conn = sqlite3.connect("../data/rag_database.sqlite")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        final_answer = ""

        # --- STEP 1: DYNAMIC SCHEMA DISCOVERY ---
        cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT IN ('sqlite_sequence', 'user_docs', 'vec_user_docs')")
        tables = cursor.fetchall()
        schema_context = "\n".join([f"Table '{t['name']}' Schema: {t['sql']}" for t in tables])

        # --- STEP 2: THE ROUTER AGENT ---
        # --- STEP 2: THE ROUTER AGENT (JSON MODE) ---
        router_response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a data routing API. You must output valid JSON. If the query requires structured data (employees, income, metrics, database tables), output exactly: {\"route\": \"SQL\"}. If the query requires unstructured text (policies, handbooks, guidelines), output exactly: {\"route\": \"DOC\"}."},
                {"role": "user", "content": req.prompt}
            ],
            model="openai/gpt-oss-20b",
            temperature=0,
            response_format={"type": "json_object"}
        )
        
        # Safely parse the guaranteed JSON object
        try:
            route_data = json.loads(router_response.choices[0].message.content)
            route_decision = route_data.get("route", "DOC").upper()
        except json.JSONDecodeError:
            # Fallback only if the LLM completely fails to generate valid JSON
            route_decision = "DOC"

       
        # --- STEP 3: DYNAMIC EXECUTION ---
        if "SQL" in route_decision:
            print("Router selected: STRUCTURED SQL PIPELINE")
            
            system_prompt = f"You are a SQLite expert. Write a raw SQL query based on these available tables:\n{schema_context}\nReturn ONLY the SQL string, no markdown, no quotes. ALWAYS append 'LIMIT 10'."
            
            sql_response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": req.prompt}
                ],
                model="openai/gpt-oss-20b",
            )
            raw_sql = sql_response.choices[0].message.content.strip()

            try:
                cursor.execute(raw_sql)
                rows = [dict(row) for row in cursor.fetchall()][:10]
            except Exception as e:
                rows = [{"error": f"Invalid SQL generated: {str(e)}"}]

            synth_response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "Answer the user clearly using the provided database results. If the data is empty, state that no records were found."},
                    {"role": "user", "content": f"Question: {req.prompt}\nDatabase Results: {json.dumps(rows)}"}
                ],
                model="openai/gpt-oss-20b",
            )
            final_answer = synth_response.choices[0].message.content

        else:
            print("Router selected: VECTOR DOCUMENT PIPELINE")
            
            # Convert user prompt to embedding vector
            query_embedding = model.encode(req.prompt)
            
            # Perform K-Nearest Neighbors (KNN) semantic search
            query = """
                SELECT user_docs.content 
                FROM vec_user_docs
                JOIN user_docs ON user_docs.id = vec_user_docs.rowid
                WHERE vec_user_docs.embedding MATCH ? AND vec_user_docs.k = 5
            """
            
            cursor.execute(query, [sqlite_vec.serialize_float32(query_embedding)])
            rows = [dict(row) for row in cursor.fetchall()]

            synth_response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "Answer the user strictly using the provided document context. If the answer is not in the context, state that."},
                    {"role": "user", "content": f"Question: {req.prompt}\nContext: {json.dumps(rows)}"}
                ],
                model="openai/gpt-oss-20b",
            )
            final_answer = synth_response.choices[0].message.content

        conn.close()
        return {"answer": final_answer}

    except Exception as e:
        print(f"API ERROR: {str(e)}")
        return {"error": str(e)}