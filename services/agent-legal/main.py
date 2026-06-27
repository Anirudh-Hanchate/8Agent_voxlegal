"""
VoxLegal Agent 2: Legal Retrieval Service
Deployed as a standalone FastAPI microservice on Render.

This agent has its OWN database — ChromaDB with Indian law PDFs.

Endpoint: POST /retrieve
Input: { "query": "...", "case_profile": {...} }
Output: { "legal_summary": "...", "sources": [...] }
"""

import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

# ChromaDB + embeddings for RAG
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

app = FastAPI(
    title="VoxLegal Agent 2 — Legal Retrieval",
    description="RAG-based retrieval of Indian law statutes with case-aware queries",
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

# ── This Agent's Own Database ──
DB_PATH = os.environ.get("CHROMA_DB_PATH", "./data/law_db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

print(f"Loading vector database from {DB_PATH}...")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

try:
    vectordb = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    print(f"[SUCCESS] Vector database loaded.")
except Exception as e:
    print(f"[WARNING] Vector database not found at {DB_PATH}. RAG will fail until indexed.")
    retriever = None


# ── Request / Response Models ──

class RetrieveRequest(BaseModel):
    query: str
    case_profile: dict = {}
    lang: str = "en-IN"


class SourceDoc(BaseModel):
    source: str
    page: str
    snippet: str = ""


class RetrieveResponse(BaseModel):
    legal_summary: str
    sources: list[dict]
    agent: str = "Legal Retrieval"


# ── Case-type keyword boosting ──

LEGAL_TERMS = {
    "employment": "Industrial Disputes Act labour termination retrenchment Section 25 wages gratuity",
    "consumer": "Consumer Protection Act 2019 deficiency complaint District Commission",
    "criminal": "Indian Penal Code Bharatiya Nyaya Sanhita offence punishment FIR",
    "civil": "Code of Civil Procedure suit decree injunction plaint",
    "family": "Hindu Marriage Act divorce maintenance custody Section 13",
    "property": "Transfer of Property Act registration possession title deed",
    "cyber": "Information Technology Act 2000 cyber crime Section 66",
    "constitutional": "Constitution of India fundamental rights Article writ",
    "tax": "Income Tax Act GST assessment return",
}

SYNTHESIS_PROMPT = """You are an expert Indian legal researcher.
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


def build_retrieval_query(case_profile: dict, original_query: str) -> str:
    """Build a targeted query boosted with case-type legal terms."""
    case_type = case_profile.get("case_type", "general")
    core_issue = case_profile.get("core_issue", original_query)
    key_facts = case_profile.get("key_facts", [])

    parts = [core_issue]
    boost = LEGAL_TERMS.get(case_type, "")
    if boost:
        parts.append(boost)
    if key_facts:
        parts.append(" ".join(key_facts[:3]))

    return " ".join(parts)


def format_documents(docs) -> str:
    """Format retrieved documents into readable context."""
    sections = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        sections.append(f"[Source {i}: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


# ── Endpoints ──

@app.get("/health")
def health():
    db_status = "loaded" if retriever else "not loaded"
    return {"status": "ok", "agent": "Legal Retrieval", "database": db_status}


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query is required")

    if retriever is None:
        raise HTTPException(status_code=503, detail="Vector database not loaded. Run indexing first.")

    # Build targeted retrieval query
    retrieval_query = build_retrieval_query(req.case_profile, req.query)

    # Retrieve from ChromaDB
    docs = retriever.invoke(retrieval_query)
    legal_context = format_documents(docs)

    # Synthesize with LLM
    case_type = req.case_profile.get("case_type", "general")
    core_issue = req.case_profile.get("core_issue", req.query)
    key_facts = req.case_profile.get("key_facts", [])

    prompt = SYNTHESIS_PROMPT.format(
        case_type=case_type,
        core_issue=core_issue,
        key_facts=", ".join(key_facts) if key_facts else "Not specified",
        legal_context=legal_context,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1500,
        )
        summary = response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    # Extract sources
    sources = []
    for doc in docs:
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": str(doc.metadata.get("page", "?")),
            "snippet": doc.page_content[:150] + "...",
        })

    return RetrieveResponse(legal_summary=summary, sources=sources)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8002)))
