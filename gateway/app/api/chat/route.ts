import { NextResponse } from 'next/server';
import sqlite3 from 'sqlite3';
import { open } from 'sqlite';
import Groq from 'groq-sdk';
import path from 'path';

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

export async function POST(req: Request) {
  try {
    const { prompt, role } = await req.json();
    let finalAnswer = "";

    const dbPath = path.join(process.cwd(), '../data/rag_database.sqlite');
    const db = await open({
      filename: dbPath,
      driver: sqlite3.Database
    });

    if (role === 'admin') {
      // --- TEXT-TO-SQL PIPELINE ---
      const sqlGeneration = await groq.chat.completions.create({
        messages: [
          { 
            role: 'system', 
            // INSTRUCTION UPDATE: Force the LLM to cap its queries
           content: "You are a SQLite expert. Write a raw SQL query for the table: admin_sales. The table has these columns: Age, Attrition, BusinessTravel, DailyRate, Department, DistanceFromHome, Education, EducationField, EmployeeCount, EmployeeNumber, EnvironmentSatisfaction, Gender, HourlyRate, JobInvolvement, JobLevel, JobRole, JobSatisfaction, MaritalStatus, MonthlyIncome, MonthlyRate. Return ONLY the SQL string, no markdown, no quotes. ALWAYS append 'LIMIT 10'."
          },
          { role: 'user', content: prompt }
        ],
        model: 'openai/gpt-oss-20b',
      });
      
      const rawSql = sqlGeneration.choices[0]?.message?.content?.trim() || "";
      
      // ERROR HANDLING: Catch hallucinated SQL syntax
      let queryResults = [];
      try {
        queryResults = await db.all(rawSql);
      } catch (e) {
        queryResults = [{ error: "Could not generate valid SQL for this prompt." }];
      }

      // JAVASCRIPT SAFETY NET: Strictly slice the array before passing to the next LLM
      const safeResults = queryResults.slice(0, 10);

      const synthesis = await groq.chat.completions.create({
        messages: [
          { role: 'system', content: "Answer the user's question clearly using the provided database results. If no data is relevant, state that." },
          { role: 'user', content: `Question: ${prompt}\nDatabase Results: ${JSON.stringify(safeResults)}` }
        ],
        model: 'openai/gpt-oss-20b',
      });
      finalAnswer = synthesis.choices[0]?.message?.content || "";

    } else {
      // --- KEYWORD SEARCH PIPELINE ---
      const keywords = prompt.split(' ').filter((word: string) => word.length > 3);
      
      let sqlQuery = `SELECT content FROM user_docs`;
      let params: string[] = [];

      if (keywords.length > 0) {
        const likeClauses = keywords.map(() => `content LIKE ?`).join(' OR ');
        sqlQuery += ` WHERE ${likeClauses}`;
        params = keywords.map((k: string) => `%${k}%`);
      }
      
      sqlQuery += ` LIMIT 5`; 
      const contextRows = await db.all(sqlQuery, ...params);
      
      const synthesis = await groq.chat.completions.create({
        messages: [
          { role: 'system', content: "Answer the user's question strictly using the provided manual context." },
          { role: 'user', content: `Question: ${prompt}\nContext: ${JSON.stringify(contextRows)}` }
        ],
        model: 'openai/gpt-oss-20b',
      });
      finalAnswer = synthesis.choices[0]?.message?.content || "";
    }

    await db.close();
    return NextResponse.json({ answer: finalAnswer });
    
  } catch (error: any) {
    console.error("API Error:", error.message);
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}