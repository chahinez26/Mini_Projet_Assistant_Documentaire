"""Base vectorielle Chroma (cosine) + persistance."""
from langchain_chroma import Chroma
from .config import Config
from .embeddings import get_embeddings
from functools import lru_cache


def build_vectorstore(chunks) -> Chroma:
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=Config.CHROMA_DIR,
        collection_name=Config.COLLECTION_NAME,
        collection_metadata={"hnsw:space": "cosine"},
    )

@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=Config.CHROMA_DIR,
        collection_name=Config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
    )