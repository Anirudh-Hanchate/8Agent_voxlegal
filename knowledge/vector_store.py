"""
Multi-collection ChromaDB manager for VoxLegal.

Manages the vector store with metadata-enriched retrieval.
Uses the existing ChromaDB setup but adds smarter query building.
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings():
    """Get the shared embedding model instance."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_vector_store(persist_directory: str = "./law_db"):
    """Load the existing ChromaDB vector store."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def get_retriever(vector_store=None, k: int = 5):
    """Get a retriever from the vector store."""
    if vector_store is None:
        vector_store = get_vector_store()
    return vector_store.as_retriever(search_kwargs={"k": k})
