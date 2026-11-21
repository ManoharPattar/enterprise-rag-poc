"use client";

import { useState } from "react";
import { Send, Bot, Database, FileText, Loader2, Sparkles } from "lucide-react";

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);

  const suggestedQueries = [
    "What is the Monthly Income for Employee Number 2?",
    "Explain the company policy regarding vacation time.",
    "List the top 3 Job Roles with the highest Monthly Income."
  ];

  const handleQuery = async (queryToSubmit: string) => {
    if (!queryToSubmit.trim()) return;
    
    setPrompt(queryToSubmit);
    setLoading(true);
    setAnswer("");

    try {
      const res = await fetch("http://127.0.0.1:8000/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: queryToSubmit }),
      });
      
      const data = await res.json();
      setAnswer(data.answer || data.error || "An unknown error occurred.");
    } catch (err) {
      setAnswer("Failed to connect to the routing agent. Is the Python backend running?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans selection:bg-blue-200">
      {/* Top Navigation / Header */}
      <header className="bg-white border-b border-slate-200 px-8 py-5 flex items-center justify-between shadow-sm sticky top-0 z-10">
        <div className="flex items-center gap-3">
          <div className="bg-blue-600 p-2 rounded-lg text-white">
            <Sparkles size={20} />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-800">Enterprise RAG Smart Chatbot</h1>
            <p className="text-xs text-slate-500 font-medium">Enterprise Data & Document Intelligence</p>
          </div>
        </div>
        <div className="flex gap-4 text-slate-400">
          <Database size={20} title="SQL Pipeline Active" />
          <FileText size={20} title="Vector Pipeline Active" />
        </div>
      </header>

      <main className="max-w-4xl mx-auto px-6 py-12 flex flex-col gap-8">
        
        {/* Search Input Section */}
        <section className="bg-white rounded-2xl shadow-sm border border-slate-200 p-2 focus-within:ring-4 focus-within:ring-blue-50 focus-within:border-blue-300 transition-all duration-300">
          <form 
            onSubmit={(e) => { e.preventDefault(); handleQuery(prompt); }}
            className="flex items-center gap-3"
          >
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Ask anything about employee data, attrition, or company policies..."
              className="flex-1 w-full p-4 outline-none text-lg bg-transparent placeholder-slate-400"
              disabled={loading}
            />
            <button
              type="submit"
              disabled={loading || !prompt.trim()}
              className="bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white p-4 rounded-xl transition-colors flex items-center justify-center min-w-[64px]"
            >
              {loading ? <Loader2 className="animate-spin" size={24} /> : <Send size={24} />}
            </button>
          </form>
        </section>

        {/* Suggested Queries (Empty State) */}
        {!answer && !loading && (
          <section className="flex flex-col items-center justify-center mt-12 text-center animate-in fade-in slide-in-from-bottom-4 duration-700">
            <div className="bg-blue-50 text-blue-600 p-4 rounded-full mb-4">
              <Bot size={32} />
            </div>
            <h2 className="text-2xl font-semibold mb-2 text-slate-700">How can I help you today?</h2>
            <p className="text-slate-500 mb-8 max-w-lg">
              The agent will autonomously route your question to the structured SQLite database or the unstructured Vector embeddings.
            </p>
            <div className="flex flex-wrap gap-3 justify-center max-w-2xl">
              {suggestedQueries.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => handleQuery(q)}
                  className="bg-white border border-slate-200 hover:border-blue-400 hover:shadow-md text-sm text-slate-600 py-2.5 px-5 rounded-full transition-all text-left"
                >
                  {q}
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Loading State */}
        {loading && (
          <div className="flex flex-col items-center justify-center py-20 text-slate-400 gap-4 animate-in fade-in">
            <Loader2 size={40} className="animate-spin text-blue-500" />
            <p className="text-sm font-medium animate-pulse">Routing query and analyzing data...</p>
          </div>
        )}

        {/* Results Section */}
        {answer && !loading && (
          <section className="bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden animate-in slide-in-from-bottom-4 fade-in duration-500">
            <div className="bg-slate-50 border-b border-slate-200 px-6 py-4 flex items-center gap-3">
              <Bot size={20} className="text-blue-600" />
              <h3 className="font-semibold text-slate-700 text-sm tracking-wide uppercase">Synthesized Answer</h3>
            </div>
            <div className="p-6 md:p-8 text-slate-700 leading-relaxed whitespace-pre-wrap text-lg">
              {answer}
            </div>
          </section>
        )}

      </main>
    </div>
  );
}