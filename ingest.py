# ingest.py
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

load_dotenv()

PDF_PATH = "data/Biologi_BS_KLS_XII.pdf"
FAISS_INDEX_DIR = "faiss_index"
EMBEDDING_MODEL = "text-embedding-3-large"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY tidak ditemukan di file .env")

# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

# 2. Embedding model OpenAI
embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=OPENAI_API_KEY
)

# 3. Semantic Chunking
text_splitter = SemanticChunker(
    embeddings=embeddings
)

docs = text_splitter.split_documents(documents)

# 4. Build FAISS index
vectorstore = FAISS.from_documents(
    documents=docs,
    embedding=embeddings,
    normalize_L2=True,
    distance_strategy=DistanceStrategy.COSINE,
)

# 5. Save index
vectorstore.save_local(FAISS_INDEX_DIR)

print(f"✅ FAISS index berhasil dibuat di folder: {FAISS_INDEX_DIR}")
print(f"✅ Total semantic chunks: {len(docs)}")