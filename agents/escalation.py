"""
Agent 8: Escalation Agent

The safety net. Reviews confidence scores from all agents and:
- Flags cases that need a human lawyer
- Adds mandatory legal disclaimers
- Identifies constitutional / criminal matters that AI shouldn't handle
- Suggests when to seek professional help
"""

from agents.base_agent import BaseAgent


ESCALATION_CATEGORIES = {
    "criminal": {
        "threshold": 0.0,  # Always flag criminal matters
        "message": "🔴 This appears to involve criminal law. While we can provide legal information, "
                   "you should immediately consult a criminal defense advocate. "
                   "If you are in danger, contact the police (100) or emergency services (112).",
    },
    "constitutional": {
        "threshold": 0.0,  # Always flag constitutional matters
        "message": "🔴 This involves constitutional interpretation. You should consult a senior advocate "
                   "or approach the High Court/Supreme Court with proper legal representation.",
    },
}

LOW_CONFIDENCE_THRESHOLD = 0.5
MEDIUM_CONFIDENCE_THRESHOLD = 0.7

DISCLAIMER = (
    "⚖️ **Legal Disclaimer**: VoxLegal provides legal *information*, procedural guidance, "
    "and document assistance based on Indian law. This is NOT legal advice. "
    "Final legal decisions should always be made in consultation with a qualified advocate. "
    "Laws may have been amended after our database was last updated."
)


class EscalationAgent(BaseAgent):
    """Reviews confidence and flags cases requiring human lawyers."""

    name = "Escalation Check"
    description = "Determines if the case needs human lawyer intervention and adds disclaimers."

    def process(self, state: dict) -> dict:
        profile = state.get("case_profile", {})
        case_type = profile.get("case_type", "other")
        case_confidence = state.get("case_confidence", 0.5)

        escalation = {
            "needs_lawyer": False,
            "urgency": "normal",
            "reasons": [],
            "recommendation": "",
            "disclaimer": DISCLAIMER,
        }

        # ── Check 1: Case type auto-escalation ──
        if case_type in ESCALATION_CATEGORIES:
            cat = ESCALATION_CATEGORIES[case_type]
            escalation["needs_lawyer"] = True
            escalation["urgency"] = "high"
            escalation["reasons"].append(cat["message"])

        # ── Check 2: Low confidence from case understanding ──
        if case_confidence < LOW_CONFIDENCE_THRESHOLD:
            escalation["needs_lawyer"] = True
            escalation["reasons"].append(
                "⚠️ Our AI had low confidence analyzing your case. "
                "A human lawyer can better understand the nuances of your situation."
            )

        # ── Check 3: Medium confidence warning ──
        elif case_confidence < MEDIUM_CONFIDENCE_THRESHOLD:
            escalation["reasons"].append(
                "ℹ️ Our analysis has moderate confidence. Consider verifying with a "
                "legal professional for important decisions."
            )

        # ── Check 4: Urgency-based escalation ──
        urgency = profile.get("urgency", "low")
        if urgency in ("high", "critical"):
            escalation["urgency"] = urgency
            escalation["reasons"].append(
                "⏰ This appears to be an urgent matter. Consider consulting a lawyer immediately."
            )

        # ── Build recommendation ──
        if escalation["needs_lawyer"]:
            escalation["recommendation"] = (
                "We strongly recommend consulting a licensed advocate for this matter. "
                "You can find lawyers through your local Bar Association or legal aid services. "
                "For free legal aid: National Legal Services Authority (NALSA) — nalsa.gov.in"
            )
        else:
            escalation["recommendation"] = (
                "Based on our analysis, you can proceed with the steps outlined above. "
                "However, for court proceedings, we recommend having a lawyer review your documents."
            )

        state["escalation"] = escalation
        return state
