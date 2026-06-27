"""
VoxLegal Agent 1: Case Understanding Service
Deployed as a standalone FastAPI microservice on Render.

Endpoint: POST /analyze
Input: { "query": "My employer fired me..." }
Output: { "case_profile": {...}, "confidence": 0.93 }
"""

import os
import json
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

app = FastAPI(
    title="VoxLegal Agent 1 — Case Understanding",
    description="Extracts structured legal case facts from user queries",
    version="1.0.0",
)

# Allow all origins for cross-service communication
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


# ── Request / Response Models ──

class AnalyzeRequest(BaseModel):
    query: str
    lang: str = "en-IN"


class CaseProfile(BaseModel):
    case_type: str = "other"
    case_type_detail: str = ""
    parties: dict = {}
    jurisdiction: str = "India"
    timeline: str = "not specified"
    core_issue: str = ""
    potential_relief: str = ""
    key_facts: list = []
    urgency: str = "low"
    confidence: float = 0.5


class AnalyzeResponse(BaseModel):
    case_profile: dict
    confidence: float
    agent: str = "Case Understanding"


# ── Prompt ──

CASE_PROMPT = """You are an expert Indian legal case analyst.
Your job is to extract structured facts from the user's legal query.

Analyze the following user query and extract key facts.
Respond ONLY with a valid JSON object (no extra text, no markdown) using this exact structure:

{{
    "case_type": "employment | consumer | criminal | civil | family | property | constitutional | cyber | tax | other",
    "case_type_detail": "A more specific description, e.g. 'wrongful termination', 'defective product'",
    "parties": {{
        "complainant": "Who is filing / affected",
        "respondent": "Who is the opposing party"
    }},
    "jurisdiction": "India (or specific state if mentioned)",
    "timeline": "Key dates or durations mentioned",
    "core_issue": "One-line summary of the main legal problem",
    "potential_relief": "What the user likely wants (compensation, reinstatement, refund, etc.)",
    "key_facts": ["fact 1", "fact 2", "fact 3"],
    "urgency": "low | medium | high | critical",
    "confidence": 0.85
}}

If information is not mentioned, use "not specified" for strings and empty lists for arrays.
The confidence field should be between 0.0 and 1.0.

User Query:
{query}

JSON Response:"""


def parse_json_response(text: str) -> dict | None:
    """Extract JSON from LLM response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    patterns = [
        r"```json\s*\n(.*?)\n\s*```",
        r"```\s*\n(.*?)\n\s*```",
        r"\{.*\}",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                candidate = match.group(1) if match.lastindex else match.group(0)
                return json.loads(candidate)
            except (json.JSONDecodeError, IndexError):
                continue
    return None


# ── Endpoints ──

@app.get("/health")
def health():
    return {"status": "ok", "agent": "Case Understanding", "model": MODEL}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query is required")

    prompt = CASE_PROMPT.format(query=req.query)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800,
        )
        text = response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    profile = parse_json_response(text)

    if profile is None:
        profile = {
            "case_type": "other",
            "case_type_detail": "Could not parse",
            "core_issue": req.query[:200],
            "key_facts": [req.query[:200]],
            "confidence": 0.4,
        }

    confidence = max(0.0, min(1.0, float(profile.get("confidence", 0.5))))
    profile["confidence"] = confidence

    return AnalyzeResponse(
        case_profile=profile,
        confidence=confidence,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8001)))
