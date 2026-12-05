"use client";

import { useState } from "react";
import { Send, Bot, Database, FileText, Loader2, Sparkles, ShieldAlert } from "lucide-react";

type RoleOption = "employee" | "analyst" | "admin";
type SourceTypeFilter = "" | "pdf" | "web";

interface ChatMeta {
  route?: string;
  blocked?: boolean;
  blockReason?: string | null;
  sources?: string[];
}

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [role, setRole] = useState<RoleOption>("employee");
  const [sourceType, setSourceType] = useState<SourceTypeFilter>("");
  const [answer, setAnswer] = useState("");
  const [meta, setMeta] = useState<ChatMeta>({});
  const [loading, setLoading] = useState(false);

  const suggestedQueries = [
    "Show top 5 orders by Sales from superstore_sales.",
    "How do I connect and set up the WNR854T wireless router?",
    "What is Infinite Context?",
  ];

  const handleQuery = async (queryToSubmit: string) => {
    if (!queryToSubmit.trim()) return;

    setPrompt(queryToSubmit);
    setLoading(true);
    setAnswer("");
    setMeta({});

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: queryToSubmit,
          role,
          source_type: sourceType || null,
        }),
      });

      const data = await res.json();

      if (!res.ok) {
        setAnswer(data.error || "An unknown error occurred.");
        return;
      }

      setAnswer(data.answer || data.error || "An unknown error occurred.");
      setMeta({
        route: data.route,
        blocked: data.blocked,
        blockReason: data.block_reason,
        sources: data.sources || [],
      });
    } catch {
      setAnswer("Failed to connect to the gateway/backend. Ensure Next.js and FastAPI are running.");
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
            <h1 className="text-xl font-bold tracking-tight text-slate-800">
              Enterprise RAG Smart Chatbot
            </h1>
            <p className="text-xs text-slate-500 font-medium">
              Governed Hybrid SQL & Vector Intelligence
            </p>
          </div>
        </div>
        <div className="flex items-center gap-4 text-slate-500 text-xs font-medium">
          <span className="flex items-center gap-1">
            <Database size={16} className="text-blue-600" /> SQL RBAC
          </span>
          <span className="flex items-center gap-1">
            <FileText size={16} className="text-emerald-600" /> Vector RAG
          </span>
        </div>
      </header>

      <main className="max-w-4xl mx-auto px-6 py-12 flex flex-col gap-6">
        {/* Role & Source Filter Controls */}
        <div className="flex flex-wrap items-center justify-between gap-4 bg-white border border-slate-200 rounded-xl px-4 py-3 shadow-sm">
          <div className="flex items-center gap-3">
            <label htmlFor="role-select" className="text-sm font-semibold text-slate-700">
              Active Role:
            </label>
            <select
              id="role-select"
              value={role}
              onChange={(e) => setRole(e.target.value as RoleOption)}
              className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm font-medium bg-slate-50 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
              disabled={loading}
            >
              <option value="employee">Employee</option>
              <option value="analyst">Analyst</option>
              <option value="admin">Admin</option>
            </select>
          </div>

          <div className="flex items-center gap-3">
            <label htmlFor="source-select" className="text-sm font-semibold text-slate-700">
              Doc Filter:
            </label>
            <select
              id="source-select"
              value={sourceType}
              onChange={(e) => setSourceType(e.target.value as SourceTypeFilter)}
              className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm font-medium bg-slate-50 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
              disabled={loading}
            >
              <option value="">All Sources (PDF + Web)</option>
              <option value="pdf">PDFs Only</option>
              <option value="web">Web Pages Only</option>
            </select>
          </div>
        </div>

        {/* Search Input Section */}
        <section className="bg-white rounded-2xl shadow-sm border border-slate-200 p-2 focus-within:ring-4 focus-within:ring-blue-50 focus-within:border-blue-300 transition-all duration-300">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleQuery(prompt);
            }}
            className="flex items-center gap-3"
          >
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Ask anything about sales tables, setup manuals, or web articles..."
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
          <section className="flex flex-col items-center justify-center mt-8 text-center">
            <div className="bg-blue-50 text-blue-600 p-4 rounded-full mb-4">
              <Bot size={32} />
            </div>
            <h2 className="text-2xl font-semibold mb-2 text-slate-700">How can I help you today?</h2>
            <p className="text-slate-500 mb-6 max-w-lg">
              Switch roles above to test RBAC permissions, or click a sample prompt to route across SQL tables and vector documents.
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
          <div className="flex flex-col items-center justify-center py-16 text-slate-400 gap-4">
            <Loader2 size={40} className="animate-spin text-blue-500" />
            <p className="text-sm font-medium animate-pulse">
              Checking governance policy, routing query, and analyzing data...
            </p>
          </div>
        )}

        {/* Results Section */}
        {answer && !loading && (
          <section className="bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden">
            <div className="bg-slate-50 border-b border-slate-200 px-6 py-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-3">
                {meta.blocked ? (
                  <ShieldAlert size={20} className="text-red-600" />
                ) : (
                  <Bot size={20} className="text-blue-600" />
                )}
                <h3 className="font-semibold text-slate-700 text-sm tracking-wide uppercase">
                  Synthesized Answer
                </h3>
              </div>

              <div className="flex items-center gap-2 text-xs font-medium">
                <span className="px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">
                  Role: {role}
                </span>
                {meta.route && (
                  <span className="px-2.5 py-1 rounded-full bg-blue-100 text-blue-800">
                    Route: {meta.route}
                  </span>
                )}
                {meta.blocked && (
                  <span className="px-2.5 py-1 rounded-full bg-red-100 text-red-700 font-semibold">
                    Blocked
                  </span>
                )}
              </div>
            </div>

            <div className="p-6 md:p-8 text-slate-700 leading-relaxed whitespace-pre-wrap text-base">
              {answer}
            </div>

            {meta.sources && meta.sources.length > 0 && (
              <div className="px-6 py-3 bg-slate-50 border-t border-slate-200 text-xs text-slate-500">
                <strong>Sources:</strong> {meta.sources.join(", ")}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}