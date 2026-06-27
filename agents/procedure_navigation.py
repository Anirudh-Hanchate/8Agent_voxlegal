"""
Agent 4: Procedure Navigation Agent

The "Legal GPS" — tells users exactly what to do step-by-step:
- Where to file
- Which forms to use
- What fees to pay
- Deadlines to meet
- What to expect at each stage

This is what users actually pay for. Not section numbers.
"""

import json
import os
from pathlib import Path
from agents.base_agent import BaseAgent


PROCEDURE_PROMPT = """You are an expert Indian legal procedure guide.
Based on the case analysis and the procedural reference below,
create a clear step-by-step guide for the user.

Case Analysis:
- Case Type: {case_type}
- Core Issue: {core_issue}
- Jurisdiction: {jurisdiction}

Procedural Reference:
{procedure_data}

Legal Context:
{legal_summary_snippet}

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


class ProcedureNavigationAgent(BaseAgent):
    """Provides step-by-step procedural guidance — the Legal GPS."""

    name = "Procedure Navigation"
    description = "Generates step-by-step legal procedures tailored to the user's case."

    def __init__(self, llm, verbose: bool = False):
        super().__init__(llm, verbose)
        self._procedures = self._load_procedures()

    def _load_procedures(self) -> dict:
        """Load the procedures database from JSON."""
        procedures_path = Path(__file__).parent.parent / "knowledge" / "procedures.json"
        if procedures_path.exists():
            with open(procedures_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def process(self, state: dict) -> dict:
        profile = state.get("case_profile", {})
        case_type = profile.get("case_type", "other")
        core_issue = profile.get("core_issue", "")
        jurisdiction = profile.get("jurisdiction", "India")

        # Look up relevant procedures from the database
        procedure_data = self._find_relevant_procedure(case_type, core_issue)

        # Get a snippet of the legal summary for context
        legal_summary = state.get("legal_summary", "")
        legal_snippet = legal_summary[:500] if legal_summary else "No legal context available yet."

        prompt = PROCEDURE_PROMPT.format(
            case_type=case_type,
            core_issue=core_issue,
            jurisdiction=jurisdiction,
            procedure_data=procedure_data,
            legal_summary_snippet=legal_snippet,
        )

        procedure_guide = self._call_llm(prompt)

        # Also attach the raw procedure data for the frontend
        state["procedure_guide"] = procedure_guide
        state["procedure_reference"] = self._get_raw_procedure(case_type)
        return state

    def _find_relevant_procedure(self, case_type: str, core_issue: str) -> str:
        """Find the most relevant procedure from the database."""
        if not self._procedures:
            return "No procedure database loaded. Provide general procedural guidance based on Indian law."

        procedures = self._procedures.get("procedures", [])

        # Direct case type match
        matched = []
        for proc in procedures:
            proc_types = proc.get("case_types", [])
            if case_type in proc_types:
                matched.append(proc)

        # If no direct match, try keyword matching on core_issue
        if not matched:
            core_lower = core_issue.lower()
            for proc in procedures:
                keywords = proc.get("keywords", [])
                if any(kw.lower() in core_lower for kw in keywords):
                    matched.append(proc)

        if not matched:
            return "No specific procedure found in database. Provide general procedural guidance for this type of legal matter in India."

        # Format matched procedures
        result_parts = []
        for proc in matched[:2]:  # Max 2 procedures
            result_parts.append(f"Procedure: {proc.get('title', 'Unknown')}")
            result_parts.append(f"Description: {proc.get('description', '')}")
            steps = proc.get("steps", [])
            for i, step in enumerate(steps, 1):
                result_parts.append(f"  Step {i}: {step.get('action', '')}")
                if step.get("where"):
                    result_parts.append(f"    Where: {step['where']}")
                if step.get("documents"):
                    result_parts.append(f"    Documents: {', '.join(step['documents'])}")
                if step.get("timeline"):
                    result_parts.append(f"    Timeline: {step['timeline']}")
                if step.get("fee"):
                    result_parts.append(f"    Fee: {step['fee']}")
            result_parts.append("")

        return "\n".join(result_parts)

    def _get_raw_procedure(self, case_type: str) -> dict | None:
        """Get raw procedure data for frontend display."""
        if not self._procedures:
            return None
        procedures = self._procedures.get("procedures", [])
        for proc in procedures:
            if case_type in proc.get("case_types", []):
                return proc
        return None
