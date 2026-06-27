"""
VoxLegal Agent 4: Procedure Navigation Service
Deployed as a standalone FastAPI microservice on Render.

This agent has its OWN database — procedures.json with step-by-step legal guides.

Endpoint: POST /navigate
Input: { "query": "...", "case_profile": {...}, "legal_summary": "..." }
Output: { "procedure_guide": "...", "procedure_reference": {...} }
"""

import os
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

app = FastAPI(
    title="VoxLegal Agent 4 — Procedure Navigation",
    description="The Legal GPS — step-by-step procedural guidance for Indian law",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Groq LLM Client ──
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or "temp_key_placeholder"
client = Groq(api_key=GROQ_API_KEY)
MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

# ── This Agent's Own Database — Procedures ──
PROCEDURES_PATH = Path(__file__).parent / "data" / "procedures.json"
PROCEDURES = {}
if PROCEDURES_PATH.exists():
    with open(PROCEDURES_PATH, "r", encoding="utf-8") as f:
        PROCEDURES = json.load(f)
    print(f"[SUCCESS] Loaded {len(PROCEDURES.get('procedures', []))} procedures.")
else:
    print(f"[WARNING] procedures.json not found at {PROCEDURES_PATH}")


# ── Request / Response Models ──

class NavigateRequest(BaseModel):
    query: str
    case_profile: dict = {}
    legal_summary: str = ""
    lang: str = "en-IN"


class NavigateResponse(BaseModel):
    procedure_guide: str
    procedure_reference: dict | None = None
    agent: str = "Procedure Navigation"


# ── Prompt ──

PROCEDURE_PROMPT = """You are an expert Indian legal procedure guide.
Based on the case analysis and the procedural reference below,
create a clear step-by-step guide for the user.

Case Analysis:
- Case Type: {case_type}
- Core Issue: {core_issue}
- Jurisdiction: {jurisdiction}

Procedural Reference:
{procedure_data}

Legal Context (brief):
{legal_snippet}

Instructions:
1. Provide a NUMBERED step-by-step procedure the user must follow.
2. For each step, include:
   - What to do
   - Where to go (office/court/website)
   - Documents needed for that step
   - Approximate timeline
   - Any fees involved
3. Include important deadlines and limitation periods.
4. Use simple, clear language — the user is not a lawyer.
5. Add practical tips (e.g., "Keep 3 photocopies of everything").

Step-by-Step Legal Procedure:"""


def find_procedure(case_type: str, core_issue: str) -> tuple[str, dict | None]:
    """Find matching procedure from the database."""
    procedures = PROCEDURES.get("procedures", [])
    if not procedures:
        return "No procedure database loaded.", None

    matched = []
    for proc in procedures:
        if case_type in proc.get("case_types", []):
            matched.append(proc)

    if not matched:
        core_lower = core_issue.lower()
        for proc in procedures:
            if any(kw.lower() in core_lower for kw in proc.get("keywords", [])):
                matched.append(proc)

    if not matched:
        return "No specific procedure found. Provide general guidance.", None

    # Format the best match
    proc = matched[0]
    lines = [f"Procedure: {proc.get('title', 'Unknown')}"]
    lines.append(f"Description: {proc.get('description', '')}")
    for i, step in enumerate(proc.get("steps", []), 1):
        lines.append(f"  Step {i}: {step.get('action', '')}")
        if step.get("where"):
            lines.append(f"    Where: {step['where']}")
        if step.get("documents"):
            lines.append(f"    Documents: {', '.join(step['documents'])}")
        if step.get("timeline"):
            lines.append(f"    Timeline: {step['timeline']}")
        if step.get("fee"):
            lines.append(f"    Fee: {step['fee']}")

    return "\n".join(lines), proc


# ── Endpoints ──

@app.get("/health")
def health():
    proc_count = len(PROCEDURES.get("procedures", []))
    return {"status": "ok", "agent": "Procedure Navigation", "procedures_loaded": proc_count}


@app.post("/navigate", response_model=NavigateResponse)
def navigate(req: NavigateRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query is required")

    case_type = req.case_profile.get("case_type", "other")
    core_issue = req.case_profile.get("core_issue", req.query)
    jurisdiction = req.case_profile.get("jurisdiction", "India")

    procedure_data, raw_procedure = find_procedure(case_type, core_issue)
    legal_snippet = req.legal_summary[:500] if req.legal_summary else "No legal context."

    prompt = PROCEDURE_PROMPT.format(
        case_type=case_type,
        core_issue=core_issue,
        jurisdiction=jurisdiction,
        procedure_data=procedure_data,
        legal_snippet=legal_snippet,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1500,
        )
        guide = response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return NavigateResponse(
        procedure_guide=guide,
        procedure_reference=raw_procedure,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8004)))
