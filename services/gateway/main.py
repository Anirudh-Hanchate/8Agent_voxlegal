"""
VoxLegal API Gateway — Central Orchestrator
Deployed as a standalone FastAPI microservice on Render.

This is the BRAIN that:
1. Receives user query from the frontend
2. Calls Agent 1 first (Case Understanding)
3. Then calls Agents 2, 4 in PARALLEL (since they don't depend on each other)
4. Then calls Agent 8 (Escalation) with all results
5. Combines everything into a single response
6. Returns to frontend

Endpoint: POST /api/analyze
Endpoint: POST /api/analyze_stream (SSE)
"""

import os
import json
import asyncio
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx

app = FastAPI(
    title="VoxLegal API Gateway",
    description="Central orchestrator that calls all 8 agent APIs and combines results",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Agent Service URLs (set via environment variables on Render) ──
AGENT_URLS = {
    "case": os.environ.get("AGENT_CASE_URL", "http://localhost:8001"),
    "legal": os.environ.get("AGENT_LEGAL_URL", "http://localhost:8002"),
    "procedure": os.environ.get("AGENT_PROCEDURE_URL", "http://localhost:8004"),
    "escalation": os.environ.get("AGENT_ESCALATION_URL", "http://localhost:8008"),
}

# ── Document Checklists (stored in gateway — no LLM needed) ──
CHECKLISTS_PATH = Path(__file__).parent / "data" / "document_checklists.json"
CHECKLISTS = {}
if CHECKLISTS_PATH.exists():
    with open(CHECKLISTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        CHECKLISTS = data.get("checklists", {})
    print(f"[SUCCESS] Loaded document checklists for {len(CHECKLISTS)} case types.")

# HTTP client with timeout
HTTP_TIMEOUT = 60.0  # seconds — LLM calls can be slow


# ── Request / Response Models ──

class AnalyzeRequest(BaseModel):
    question: str
    tone: str = "empathetic"
    lang: str = "en-IN"
    chat_history: list = []


# ── Helper: Call an agent API ──

async def call_agent(client: httpx.AsyncClient, agent_name: str,
                     endpoint: str, payload: dict) -> dict:
    """Call an agent API and return its response."""
    base_url = AGENT_URLS.get(agent_name, "")
    if not base_url:
        return {"error": f"Agent {agent_name} URL not configured"}

    url = f"{base_url}{endpoint}"
    try:
        response = await client.post(url, json=payload, timeout=HTTP_TIMEOUT)
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"Agent {agent_name} returned {response.status_code}: {response.text}"}
    except httpx.TimeoutException:
        return {"error": f"Agent {agent_name} timed out"}
    except Exception as e:
        return {"error": f"Agent {agent_name} error: {str(e)}"}


# ── Endpoints ──

@app.get("/health")
async def health():
    """Check health of gateway and all agents."""
    statuses = {"gateway": "ok"}

    async with httpx.AsyncClient() as client:
        for name, url in AGENT_URLS.items():
            try:
                resp = await client.get(f"{url}/health", timeout=5.0)
                statuses[name] = resp.json() if resp.status_code == 200 else "error"
            except Exception:
                statuses[name] = "unreachable"

    return statuses


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    """
    Run the full agent pipeline (synchronous response).
    
    Flow:
    1. Agent 1 (Case Understanding) — must run first
    2. Agent 2 (Legal) + Agent 4 (Procedure) — run in PARALLEL
    3. Document Checklist — instant lookup
    4. Agent 8 (Escalation) — runs last with all results
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    async with httpx.AsyncClient() as client:

        # ── Step 1: Agent 1 — Case Understanding (must be first) ──
        case_result = await call_agent(client, "case", "/analyze", {
            "query": req.question,
            "lang": req.lang,
        })

        case_profile = case_result.get("case_profile", {})
        confidence = case_result.get("confidence", 0.5)

        # ── Step 2: Agents 2 & 4 in PARALLEL ──
        legal_task = call_agent(client, "legal", "/retrieve", {
            "query": req.question,
            "case_profile": case_profile,
            "lang": req.lang,
        })

        procedure_task = call_agent(client, "procedure", "/navigate", {
            "query": req.question,
            "case_profile": case_profile,
            "legal_summary": "",  # Not available yet during parallel
            "lang": req.lang,
        })

        # Run both simultaneously
        legal_result, procedure_result = await asyncio.gather(
            legal_task, procedure_task
        )

        # ── Step 3: Document Checklist (instant — no API call) ──
        case_type = case_profile.get("case_type", "other")
        document_checklist = CHECKLISTS.get(case_type)

        # ── Step 4: Agent 8 — Escalation (last) ──
        escalation_result = await call_agent(client, "escalation", "/check", {
            "case_profile": case_profile,
            "confidence": confidence,
        })

    # ── Combine all results ──
    return {
        "case_analysis": {
            "case_type": case_profile.get("case_type", "unknown"),
            "case_type_detail": case_profile.get("case_type_detail", ""),
            "core_issue": case_profile.get("core_issue", ""),
            "parties": case_profile.get("parties", {}),
            "jurisdiction": case_profile.get("jurisdiction", "India"),
            "key_facts": case_profile.get("key_facts", []),
            "urgency": case_profile.get("urgency", "low"),
            "confidence": confidence,
        },
        "legal_analysis": legal_result.get("legal_summary", ""),
        "procedure_guide": procedure_result.get("procedure_guide", ""),
        "document_checklist": document_checklist,
        "risk_assessment": {
            "needs_lawyer": escalation_result.get("needs_lawyer", False),
            "urgency": escalation_result.get("urgency", "normal"),
            "reasons": escalation_result.get("reasons", []),
            "recommendation": escalation_result.get("recommendation", ""),
        },
        "disclaimer": escalation_result.get("disclaimer", ""),
        "sources": legal_result.get("sources", []),
    }


@app.post("/api/analyze_stream")
async def analyze_stream(req: AnalyzeRequest):
    """
    SSE streaming endpoint — sends per-agent progress updates to frontend.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    async def generate():
        async with httpx.AsyncClient() as client:

            # ── Agent 1 ──
            yield f"data: {json.dumps({'type': 'agent_start', 'agent': 'Case Understanding'})}\n\n"
            case_result = await call_agent(client, "case", "/analyze", {
                "query": req.question, "lang": req.lang,
            })
            case_profile = case_result.get("case_profile", {})
            confidence = case_result.get("confidence", 0.5)
            yield f"data: {json.dumps({'type': 'agent_result', 'agent': 'Case Understanding', 'data': case_profile})}\n\n"

            # ── Agent 2 (parallel start) ──
            yield f"data: {json.dumps({'type': 'agent_start', 'agent': 'Legal Retrieval'})}\n\n"
            legal_task = call_agent(client, "legal", "/retrieve", {
                "query": req.question, "case_profile": case_profile, "lang": req.lang,
            })

            # ── Agent 4 (parallel start) ──
            yield f"data: {json.dumps({'type': 'agent_start', 'agent': 'Procedure Navigation'})}\n\n"
            procedure_task = call_agent(client, "procedure", "/navigate", {
                "query": req.question, "case_profile": case_profile,
                "legal_summary": "", "lang": req.lang,
            })

            legal_result, procedure_result = await asyncio.gather(legal_task, procedure_task)

            yield f"data: {json.dumps({'type': 'agent_result', 'agent': 'Legal Retrieval', 'data': legal_result.get('legal_summary', '')})}\n\n"
            yield f"data: {json.dumps({'type': 'agent_result', 'agent': 'Procedure Navigation', 'data': procedure_result.get('procedure_guide', '')})}\n\n"

            # ── Document Checklist (instant) ──
            yield f"data: {json.dumps({'type': 'agent_start', 'agent': 'Document Checklist'})}\n\n"
            case_type = case_profile.get("case_type", "other")
            checklist = CHECKLISTS.get(case_type)
            yield f"data: {json.dumps({'type': 'agent_result', 'agent': 'Document Checklist', 'data': checklist})}\n\n"

            # ── Agent 8 ──
            yield f"data: {json.dumps({'type': 'agent_start', 'agent': 'Escalation Check'})}\n\n"
            esc_result = await call_agent(client, "escalation", "/check", {
                "case_profile": case_profile, "confidence": confidence,
            })
            yield f"data: {json.dumps({'type': 'agent_result', 'agent': 'Escalation Check', 'data': esc_result})}\n\n"

            # ── Complete ──
            final = {
                "case_analysis": {
                    "case_type": case_profile.get("case_type", "unknown"),
                    "case_type_detail": case_profile.get("case_type_detail", ""),
                    "core_issue": case_profile.get("core_issue", ""),
                    "parties": case_profile.get("parties", {}),
                    "jurisdiction": case_profile.get("jurisdiction", "India"),
                    "key_facts": case_profile.get("key_facts", []),
                    "urgency": case_profile.get("urgency", "low"),
                    "confidence": confidence,
                },
                "legal_analysis": legal_result.get("legal_summary", ""),
                "procedure_guide": procedure_result.get("procedure_guide", ""),
                "document_checklist": checklist,
                "risk_assessment": {
                    "needs_lawyer": esc_result.get("needs_lawyer", False),
                    "urgency": esc_result.get("urgency", "normal"),
                    "reasons": esc_result.get("reasons", []),
                    "recommendation": esc_result.get("recommendation", ""),
                },
                "disclaimer": esc_result.get("disclaimer", ""),
                "sources": legal_result.get("sources", []),
            }
            yield f"data: {json.dumps({'type': 'complete', 'data': final})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
