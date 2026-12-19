"""Configuration centrale — chemins absolus basés sur PROJECT_ROOT."""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=True)


class Config:
    # --- Chemins absolus ---
    CORPUS_DIR     = str(PROJECT_ROOT / "data" / "documents")   # ← dossier des .md
    METADATA_PATH  = str(PROJECT_ROOT / "data" / "metadata.csv")
    QUESTIONS_PATH = str(PROJECT_ROOT / "data" / "questions_test.csv")
    CHROMA_DIR     = str(PROJECT_ROOT / "chroma_db")

    # --- Chunking ---
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100

    # --- Embeddings ---
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # --- Vector store ---
    COLLECTION_NAME = "corpus_universite_x"
    TOP_K = 5
    SIMILARITY_THRESHOLD = 0.35       # conservé pour compat
    SIMILARITY_FLOOR = 0.15           # plancher absolu (rejette hors sujet)
    RELATIVE_RATIO = 0.55             # garde >= 55% du meilleur score

    # LLM principal (Gemini)
    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    LLM_API_KEY = (os.getenv("LLM_API_KEY") or "").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

    # Second LLM (OpenRouter — nom de variables conservé "GROQ_*")
    GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://openrouter.ai/api/v1")
    GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

        # --- Providers disponibles ---
    PROVIDER_GEMINI = "gemini"
    PROVIDER_OPENROUTER = "openrouter"
    DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "openrouter")

    # Labels affichés dans l'UI
    PROVIDER_LABELS = {
        "gemini": "Gemini 3.8 Flash",
        "openrouter": "OpenRouter (free)",
    }