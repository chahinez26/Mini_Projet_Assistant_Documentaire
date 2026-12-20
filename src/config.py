"""Configuration centrale — FreeLLMAPI uniquement."""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=True)


class Config:
    # --- Chemins ---
    CORPUS_DIR     = str(PROJECT_ROOT / "data" / "documents")
    METADATA_PATH  = str(PROJECT_ROOT / "data" / "metadata.csv")
    QUESTIONS_PATH = str(PROJECT_ROOT / "data" / "questions_test.csv")
    CHROMA_DIR     = str(PROJECT_ROOT / "chroma_db")

    # --- Chunking / Retrieval ---
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    COLLECTION_NAME = "corpus_universite_x"
    TOP_K = 5
    SIMILARITY_THRESHOLD = 0.35
    SIMILARITY_FLOOR = 0.15
    RELATIVE_RATIO = 0.55

    # --- FreeLLMAPI (endpoint unique) ---
    FREELLM_BASE_URL = os.getenv("FREELLM_BASE_URL", "http://127.0.0.1:31415/v1")
    FREELLM_API_KEY  = (os.getenv("FREELLM_API_KEY") or "").strip()
    FREELLM_MODEL    = os.getenv("FREELLM_MODEL", "auto")
    FREELLM_COMPARE_MODEL = os.getenv("FREELLM_COMPARE_MODEL", "auto")
    LLM_TEMPERATURE  = float(os.getenv("LLM_TEMPERATURE", "0"))

    # --- Garde-fou ---
    if not FREELLM_API_KEY:
        raise RuntimeError(
            "❌ FREELLM_API_KEY manquante dans .env.\n"
            "Renseigne FREELLM_API_KEY=freellmapi-... (dashboard FreeLLMAPI)."
        )