"""
VoxLegal Agent 8: Escalation Service
Deployed as a standalone FastAPI microservice on Render.

NO database needed — pure rule-based logic.
NO LLM needed — instant response.

Endpoint: POST /check
Input: { "case_profile": {...}, "confidence": 0.93 }
Output: { "escalation": {...} }
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="VoxLegal Agent 8 — Escalation",
    description="Safety net — determines if a case needs human lawyer intervention",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──

class EscalationRequest(BaseModel):
    case_profile: dict = {}
    confidence: float = 0.5


class EscalationResponse(BaseModel):
    needs_lawyer: bool
    urgency: str
    reasons: list[str]
    recommendation: str
    disclaimer: str
    agent: str = "Escalation Check"


# ── Escalation Rules ──

ESCALATION_CATEGORIES = {
    "criminal": "🔴 This appears to involve criminal law. You should immediately consult a criminal defense advocate. If you are in danger, contact the police (100) or emergency services (112).",
    "constitutional": "🔴 This involves constitutional interpretation. You should consult a senior advocate or approach the High Court/Supreme Court with proper legal representation.",
}

DISCLAIMER = (
    "⚖️ Legal Disclaimer: VoxLegal provides legal information, procedural guidance, "
    "and document assistance based on Indian law. This is NOT legal advice. "
    "Final legal decisions should always be made in consultation with a qualified advocate. "
    "Laws may have been amended after our database was last updated."
)


# ── Endpoints ──

@app.get("/health")
def health():
    return {"status": "ok", "agent": "Escalation Check", "type": "rule-based"}


@app.post("/check", response_model=EscalationResponse)
def check(req: EscalationRequest):
    case_type = req.case_profile.get("case_type", "other")
    urgency = req.case_profile.get("urgency", "low")
    confidence = max(0.0, min(1.0, req.confidence))

    needs_lawyer = False
    esc_urgency = "normal"
    reasons = []

    # Rule 1: Auto-escalate criminal and constitutional matters
    if case_type in ESCALATION_CATEGORIES:
        needs_lawyer = True
        esc_urgency = "high"
        reasons.append(ESCALATION_CATEGORIES[case_type])

    # Rule 2: Low confidence
    if confidence < 0.5:
        needs_lawyer = True
        reasons.append(
            "⚠️ Our AI had low confidence analyzing your case. "
            "A human lawyer can better understand the nuances."
        )

    # Rule 3: Medium confidence warning
    elif confidence < 0.7:
        reasons.append(
            "ℹ️ Our analysis has moderate confidence. Consider verifying "
            "with a legal professional for important decisions."
        )

    # Rule 4: Urgency-based escalation
    if urgency in ("high", "critical"):
        esc_urgency = urgency
        reasons.append("⏰ This appears urgent. Consider consulting a lawyer immediately.")

    # Build recommendation
    if needs_lawyer:
        recommendation = (
            "We strongly recommend consulting a licensed advocate. "
            "Find lawyers through your local Bar Association or free legal aid: "
            "National Legal Services Authority (NALSA) — nalsa.gov.in"
        )
    else:
        recommendation = (
            "Based on our analysis, you can proceed with the steps outlined. "
            "However, for court proceedings, we recommend having a lawyer review your documents."
        )

    return EscalationResponse(
        needs_lawyer=needs_lawyer,
        urgency=esc_urgency,
        reasons=reasons,
        recommendation=recommendation,
        disclaimer=DISCLAIMER,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8008)))
