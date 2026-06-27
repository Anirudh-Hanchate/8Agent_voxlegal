from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load all your PDFs
pdf_files = [
    "it_act_2000_updated.pdf",
    "CPA2019.pdf",
    "the_code_of_civil_procedure_1908.pdf",
    "ipc.pdf",
    "constitution_of_india.pdf"
]

documents = []
for pdf in pdf_files:
    loader = PyPDFLoader(pdf)
    documents.extend(loader.load())

# Split into chunks (each chunk = one retrievable piece of law)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(documents)

# Create vector database (runs fully offline)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectordb = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./law_db"
)
print(f"Indexed {len(chunks)} law sections. Database saved.")