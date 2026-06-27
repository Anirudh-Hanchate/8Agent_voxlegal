"""
Agent 2: Legal Knowledge Retrieval Agent

Enhanced RAG agent that:
- Uses the CaseProfile from Agent 1 to form targeted queries
- Searches ChromaDB with metadata filtering
- Returns relevant statutes with citations
- Provides a synthesized legal summary
"""

from agents.base_agent import BaseAgent


LEGAL_SYNTHESIS_PROMPT = """You are an expert Indian legal researcher.
Based on the case analysis and the retrieved legal provisions below,
provide a clear legal summary.

Case Analysis:
- Case Type: {case_type}
- Core Issue: {core_issue}
- Key Facts: {key_facts}

Retrieved Legal Provisions:
{legal_context}

Instructions:
1. Cite the specific Act name and Section number for each relevant provision.
2. Explain how each provision applies to this specific case.
3. If the provisions are insufficient, clearly state what additional laws might apply.
4. Use clear, accessible language — the user is not a lawyer.

Legal Summary:"""


class LegalRetrievalAgent(BaseAgent):
    """Enhanced RAG agent with targeted retrieval based on case profile."""

    name = "Legal Retrieval"
    description = "Retrieves relevant Indian laws and statutes using case-aware RAG."

    def __init__(self, llm, retriever, verbose: bool = False):
        super().__init__(llm, verbose)
        self.retriever = retriever

    def process(self, state: dict) -> dict:
        profile = state.get("case_profile", {})
        query = state.get("query", "")

        # Build a targeted retrieval query using the case profile
        case_type = profile.get("case_type", "general")
        core_issue = profile.get("core_issue", query)
        key_facts = profile.get("key_facts", [])

        # Form a richer query for retrieval
        retrieval_query = self._build_retrieval_query(
            case_type, core_issue, key_facts, query
        )

        # Retrieve relevant legal documents
        docs = self.retriever.invoke(retrieval_query)

        # Format the retrieved context
        legal_context = self._format_documents(docs)

        # Synthesize a legal summary using LLM
        prompt = LEGAL_SYNTHESIS_PROMPT.format(
            case_type=case_type,
            core_issue=core_issue,
            key_facts=", ".join(key_facts) if key_facts else "Not specified",
            legal_context=legal_context,
        )
        summary = self._call_llm(prompt)

        # Extract sources
        sources = []
        for doc in docs:
            sources.append({
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "?"),
                "snippet": doc.page_content[:150] + "...",
            })

        state["legal_summary"] = summary
        state["legal_sources"] = sources
        state["retrieved_docs"] = docs
        return state

    def _build_retrieval_query(
        self,
        case_type: str,
        core_issue: str,
        key_facts: list,
        original_query: str,
    ) -> str:
        """Build a targeted query that improves retrieval relevance."""
        parts = [core_issue]

        # Add case-type-specific legal terms to boost retrieval
        legal_terms = {
            "employment": "Industrial Disputes Act labour termination Section 25",
            "consumer": "Consumer Protection Act 2019 deficiency complaint",
            "criminal": "Indian Penal Code Bharatiya Nyaya Sanhita offence",
            "civil": "Code of Civil Procedure suit decree",
            "family": "Hindu Marriage Act divorce maintenance custody",
            "property": "Transfer of Property Act registration possession",
            "cyber": "Information Technology Act 2000 cyber crime",
            "constitutional": "Constitution of India fundamental rights Article",
            "tax": "Income Tax Act GST assessment",
        }

        boost = legal_terms.get(case_type, "")
        if boost:
            parts.append(boost)

        if key_facts:
            parts.append(" ".join(key_facts[:3]))

        return " ".join(parts)

    def _format_documents(self, docs) -> str:
        """Format retrieved documents into a readable context string."""
        sections = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            sections.append(
                f"[Source {i}: {source}, Page {page}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(sections)
