"""
Vector Store Utility
Handles: embedding generation with Gemini + ChromaDB persistence
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import chromadb
import os
import shutil

CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_chatbot"


def _get_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """
    Return a Gemini embedding model instance.
    Model: models/text-embedding-004  (768-dim dense vectors)
    """
    os.environ["GOOGLE_API_KEY"] = api_key
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2", google_api_key=api_key)


def create_vector_store(chunks: list[Document], api_key: str) -> Chroma:
    """
    1. Generate embeddings for all chunks using Gemini.
    2. Store them in ChromaDB (persisted to disk).

    How it works:
    - Each chunk's text is converted to a 768-dim float vector.
    - ChromaDB indexes these vectors using HNSW (Hierarchical Navigable Small World)
      for fast approximate nearest-neighbor (ANN) search.
    - Similarity metric: cosine similarity.
    """
    # Clear old collection via ChromaDB API (avoids file-lock issues on Windows)
    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        client.delete_collection(COLLECTION_NAME)
        del client  # release the SQLite lock
    except Exception:
        pass  # collection may not exist yet

    embeddings = _get_embeddings(api_key)

    vectorstore = Chroma.from_documents(
        documents         = chunks,
        embedding         = embeddings,
        persist_directory  = CHROMA_PERSIST_DIR,
        collection_name    = COLLECTION_NAME,
    )
    return vectorstore


def load_vector_store(api_key: str) -> Chroma:
    """
    Load an existing ChromaDB collection from disk.
    """
    embeddings = _get_embeddings(api_key)
    return Chroma(
        persist_directory  = CHROMA_PERSIST_DIR,
        collection_name    = COLLECTION_NAME,
        embedding_function = embeddings,
    )


def clear_vector_store():
    """Delete the persisted ChromaDB directory."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        client.delete_collection(COLLECTION_NAME)
        del client
    except Exception:
        pass
    # Also try to remove the directory (safe cleanup)
    try:
        if os.path.exists(CHROMA_PERSIST_DIR):
            shutil.rmtree(CHROMA_PERSIST_DIR)
    except PermissionError:
        pass  # locked by another process; collection already cleared above
