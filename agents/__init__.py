"""
VoxLegal AI Legal Operating System — Agent Package
8 specialized agents orchestrated by LangGraph.
"""

from agents.base_agent import BaseAgent
from agents.case_understanding import CaseUnderstandingAgent
from agents.legal_retrieval import LegalRetrievalAgent
from agents.procedure_navigation import ProcedureNavigationAgent
from agents.escalation import EscalationAgent

__all__ = [
    "BaseAgent",
    "CaseUnderstandingAgent",
    "LegalRetrievalAgent",
    "ProcedureNavigationAgent",
    "EscalationAgent",
]
