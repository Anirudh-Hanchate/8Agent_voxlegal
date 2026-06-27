"""
Index law PDFs into ChromaDB for Agent 2.

Run this locally to build the database, then upload law_db/ to Render.

Usage:
    python index_laws.py
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

# Resolve absolute paths relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))  # Points to project root where PDFs are
DB_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "data/law_db"))


pdf_files = [
    "it_act_2000_updated.pdf",
    "CPA2019.pdf",
    "the_code_of_civil_procedure_1908.pdf",
    "ipc.pdf",
    "constitution_of_india.pdf",
    "motor_vehicles_act.pdf",
    "hindu_marriage_act_1955.pdf",
    "industrial_disputes_act_1947.pdf",
    "transfer_of_property_act_1882.pdf",
    "rti_act_2005.pdf"
]

documents = []
for pdf in pdf_files:
    pdf_path = os.path.join(PDF_DIR, pdf)
    if os.path.exists(pdf_path):
        print(f"Loading {pdf}...")
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())
    else:
        print(f"[WARNING] {pdf} not found at {pdf_path}, skipping.")

if not documents:
    print("[ERROR] No documents loaded. Check PDF paths.")
    exit(1)

print(f"Loaded {len(documents)} pages from {len(pdf_files)} PDFs.")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks.")

# Create vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectordb = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory=DB_PATH,
)
print(f"[SUCCESS] Indexed {len(chunks)} law sections. Database saved to {DB_PATH}")
