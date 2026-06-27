"""
Agent 1: Case Understanding Agent

Extracts structured facts from the user's raw legal query:
- Case type (employment, consumer, criminal, civil, family, property, etc.)
- Parties involved
- Jurisdiction / location
- Timeline
- Core legal issue
- Potential relief sought
- Confidence score
"""

from agents.base_agent import BaseAgent


CASE_UNDERSTANDING_PROMPT = """You are an expert Indian legal case analyst.
Your job is to extract structured facts from the user's legal query.

Analyze the following user query and extract key facts.
Respond ONLY with a valid JSON object (no extra text) using this exact structure:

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
The confidence field should be between 0.0 and 1.0 — how confident you are in your analysis.

User Query:
{query}

JSON Response:"""


class CaseUnderstandingAgent(BaseAgent):
    """Extracts structured case facts from raw user input."""

    name = "Case Understanding"
    description = "Analyzes the user's query to extract case type, parties, issues, and key facts."

    def process(self, state: dict) -> dict:
        query = state.get("query", "")
        if not query:
            state["case_profile"] = {"error": "No query provided"}
            state["case_confidence"] = 0.0
            return state

        prompt = CASE_UNDERSTANDING_PROMPT.format(query=query)
        response = self._call_llm(prompt)

        # Parse the structured output
        profile = self._parse_json_from_response(response)

        if profile is None:
            # Fallback: create a minimal profile from the raw response
            profile = {
                "case_type": "other",
                "case_type_detail": "Could not parse — raw analysis available",
                "core_issue": query[:200],
                "key_facts": [query[:200]],
                "raw_analysis": response,
                "confidence": 0.4,
            }

        confidence = self._clamp_confidence(profile.get("confidence", 0.5))
        profile["confidence"] = confidence

        state["case_profile"] = profile
        state["case_confidence"] = confidence
        return state
