import { NextResponse } from 'next/server';

export async function POST(req: Request) {
  try {
    const { prompt, role, source_type } = await req.json();

    if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
      return NextResponse.json({ error: 'Prompt is required.' }, { status: 400 });
    }

    const allowedRoles = ['admin', 'analyst', 'employee'];
    const verifiedRole = allowedRoles.includes(role) ? role : 'employee';

    const allowedSourceTypes = ['pdf', 'web'];
    const verifiedSourceType = allowedSourceTypes.includes(source_type) ? source_type : null;

    const backendRes = await fetch('http://127.0.0.1:8000/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt: prompt.trim(),
        role: verifiedRole,
        source_type: verifiedSourceType,
      }),
    });

    const data = await backendRes.json();

    if (!backendRes.ok) {
      return NextResponse.json(
        { error: data.detail || data.error || 'FastAPI backend error' },
        { status: backendRes.status }
      );
    }

    return NextResponse.json(data);
  } catch (error: any) {
    console.error('Gateway API Error:', error.message);
    return NextResponse.json(
      { error: error.message || 'Failed to reach FastAPI backend.' },
      { status: 500 }
    );
  }
}
