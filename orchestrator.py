"""
VoxLegal LangGraph Orchestrator

The brain of the AI Legal Operating System.
Routes user queries through 4 agents (Phase 1) in sequence:

  Case Understanding → Legal Retrieval → Procedure Navigation → Escalation
                                                                    ↓
                                                             Final Response

Uses LangGraph for stateful workflow management.
Falls back to a simple sequential pipeline if LangGraph is not available.
"""

import json
from typing import TypedDict, Any
from pathlib import Path

# Try LangGraph first, fall back to simple sequential execution
try:
    from langgraph.graph import StateGraph, END
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    print("[Orchestrator] LangGraph not installed — using sequential pipeline fallback")

from langchain_ollama import OllamaLLM
from agents.case_understanding import CaseUnderstandingAgent
from agents.legal_retrieval import LegalRetrievalAgent
from agents.procedure_navigation import ProcedureNavigationAgent
from agents.escalation import EscalationAgent
from knowledge.vector_store import get_retriever


# ── State Schema ──────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    """State that flows through the agent pipeline."""
    # Input
    query: str
    tone: str
    lang: str
    chat_history: list

    # Agent 1: Case Understanding
    case_profile: dict
    case_confidence: float

    # Agent 2: Legal Retrieval
    legal_summary: str
    legal_sources: list
    retrieved_docs: Any

    # Agent 4: Procedure Navigation
    procedure_guide: str
    procedure_reference: dict | None

    # Agent 8: Escalation
    escalation: dict

    # Document checklist (from knowledge base, not an agent)
    document_checklist: dict | None


# ── Orchestrator ──────────────────────────────────────────────

class VoxLegalOrchestrator:
    """
    Orchestrates the 4-agent pipeline for VoxLegal.

    Usage:
        orchestrator = VoxLegalOrchestrator()
        result = orchestrator.run("My employer fired me without notice")
    """

    def __init__(self, llm=None, retriever=None, verbose: bool = False):
        # Use provided LLM or create default
        self.llm = llm or OllamaLLM(model="mistral")
        self.retriever = retriever or get_retriever()
        self.verbose = verbose

        # Initialize agents
        self.case_agent = CaseUnderstandingAgent(self.llm, verbose=verbose)
        self.legal_agent = LegalRetrievalAgent(self.llm, self.retriever, verbose=verbose)
        self.procedure_agent = ProcedureNavigationAgent(self.llm, verbose=verbose)
        self.escalation_agent = EscalationAgent(self.llm, verbose=verbose)

        # Load document checklists
        self._checklists = self._load_checklists()

        # Build LangGraph if available
        if HAS_LANGGRAPH:
            self.graph = self._build_graph()
        else:
            self.graph = None

    def _load_checklists(self) -> dict:
        """Load document checklists from JSON."""
        path = Path(__file__).parent / "knowledge" / "document_checklists.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("checklists", {})
        return {}

    # ── LangGraph Pipeline ────────────────────────────────────

    def _build_graph(self):
        """Build the LangGraph state machine."""
        graph = StateGraph(AgentState)

        # Add agent nodes
        graph.add_node("case_understanding", self._run_case_understanding)
        graph.add_node("legal_retrieval", self._run_legal_retrieval)
        graph.add_node("document_checklist", self._run_document_checklist)
        graph.add_node("procedure_navigation", self._run_procedure_navigation)
        graph.add_node("escalation", self._run_escalation)

        # Define edges (sequential pipeline)
        graph.set_entry_point("case_understanding")
        graph.add_edge("case_understanding", "legal_retrieval")
        graph.add_edge("legal_retrieval", "document_checklist")
        graph.add_edge("document_checklist", "procedure_navigation")
        graph.add_edge("procedure_navigation", "escalation")
        graph.add_edge("escalation", END)

        return graph.compile()

    # ── Node functions (wrap agents for LangGraph) ────────────

    def _run_case_understanding(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("\n━━━ Agent 1: Case Understanding ━━━")
        return self.case_agent.process(dict(state))

    def _run_legal_retrieval(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("\n━━━ Agent 2: Legal Retrieval ━━━")
        return self.legal_agent.process(dict(state))

    def _run_document_checklist(self, state: AgentState) -> AgentState:
        """Attach document checklist based on case type (no LLM call needed)."""
        if self.verbose:
            print("\n━━━ Document Checklist ━━━")
        profile = state.get("case_profile", {})
        case_type = profile.get("case_type", "other")
        checklist = self._checklists.get(case_type)
        state = dict(state)
        state["document_checklist"] = checklist
        return state

    def _run_procedure_navigation(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("\n━━━ Agent 4: Procedure Navigation ━━━")
        return self.procedure_agent.process(dict(state))

    def _run_escalation(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("\n━━━ Agent 8: Escalation Check ━━━")
        return self.escalation_agent.process(dict(state))

    # ── Public API ────────────────────────────────────────────

    def run(self, query: str, tone: str = "empathetic", lang: str = "en-IN",
            chat_history: list = None) -> dict:
        """
        Run the full agent pipeline on a user query.

        Returns a dict with all agent outputs.
        """
        initial_state: AgentState = {
            "query": query,
            "tone": tone,
            "lang": lang,
            "chat_history": chat_history or [],
        }

        if self.graph:
            # Use LangGraph
            result = self.graph.invoke(initial_state)
        else:
            # Sequential fallback
            result = self._run_sequential(initial_state)

        return self._format_response(result)

    def _run_sequential(self, state: dict) -> dict:
        """Fallback: run agents sequentially without LangGraph."""
        state = self._run_case_understanding(state)
        state = self._run_legal_retrieval(state)
        state = self._run_document_checklist(state)
        state = self._run_procedure_navigation(state)
        state = self._run_escalation(state)
        return state

    def run_streaming(self, query: str, tone: str = "empathetic",
                      lang: str = "en-IN", chat_history: list = None):
        """
        Generator that yields SSE events as each agent completes.

        Yields JSON strings for each stage:
        - {"type": "agent_start", "agent": "Case Understanding"}
        - {"type": "agent_result", "agent": "Case Understanding", "data": {...}}
        - {"type": "complete", "data": {...}}
        """
        state = {
            "query": query,
            "tone": tone,
            "lang": lang,
            "chat_history": chat_history or [],
        }

        agents = [
            ("Case Understanding", self._run_case_understanding, "case_profile"),
            ("Legal Retrieval", self._run_legal_retrieval, "legal_summary"),
            ("Document Checklist", self._run_document_checklist, "document_checklist"),
            ("Procedure Navigation", self._run_procedure_navigation, "procedure_guide"),
            ("Escalation Check", self._run_escalation, "escalation"),
        ]

        for agent_name, agent_fn, result_key in agents:
            # Signal agent start
            yield json.dumps({
                "type": "agent_start",
                "agent": agent_name,
            })

            # Run agent
            try:
                state = agent_fn(state)
                result_data = state.get(result_key, {})

                # Make result_data JSON-serializable
                serializable_data = result_data
                if not isinstance(result_data, (str, dict, list, int, float, bool, type(None))):
                    serializable_data = str(result_data)

                yield json.dumps({
                    "type": "agent_result",
                    "agent": agent_name,
                    "data": serializable_data,
                })
            except Exception as e:
                yield json.dumps({
                    "type": "agent_error",
                    "agent": agent_name,
                    "error": str(e),
                })

        # Final combined response
        yield json.dumps({
            "type": "complete",
            "data": self._format_response(state),
        })

    # ── Response Formatting ───────────────────────────────────

    def _format_response(self, state: dict) -> dict:
        """Format the final pipeline output for the API."""
        profile = state.get("case_profile", {})
        escalation = state.get("escalation", {})
        sources = state.get("legal_sources", [])

        # Clean sources for JSON (remove doc objects)
        clean_sources = []
        for s in sources:
            clean_sources.append({
                "source": s.get("source", "Unknown"),
                "page": s.get("page", "?"),
            })

        return {
            "case_analysis": {
                "case_type": profile.get("case_type", "unknown"),
                "case_type_detail": profile.get("case_type_detail", ""),
                "core_issue": profile.get("core_issue", ""),
                "parties": profile.get("parties", {}),
                "jurisdiction": profile.get("jurisdiction", "India"),
                "key_facts": profile.get("key_facts", []),
                "urgency": profile.get("urgency", "low"),
                "confidence": profile.get("confidence", 0.5),
            },
            "legal_analysis": state.get("legal_summary", ""),
            "procedure_guide": state.get("procedure_guide", ""),
            "document_checklist": state.get("document_checklist"),
            "risk_assessment": {
                "needs_lawyer": escalation.get("needs_lawyer", False),
                "urgency": escalation.get("urgency", "normal"),
                "reasons": escalation.get("reasons", []),
                "recommendation": escalation.get("recommendation", ""),
            },
            "disclaimer": escalation.get("disclaimer", ""),
            "sources": clean_sources,
        }
