"""Script d'indexation : charge, découpe, embed, stocke dans Chroma."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loader import load_documents, split_documents
from src.vectorstore import build_vectorstore


def main():
    print("→ Chargement des documents…")
    docs = load_documents()
    print(f"   {len(docs)} documents chargés")

    print("→ Découpage en passages…")
    chunks = split_documents(docs)
    print(f"   {len(chunks)} passages créés")

    print("→ Création des embeddings + indexation Chroma…")
    build_vectorstore(chunks)
    print("✅ Index prêt dans 'chroma_db/'")


if __name__ == "__main__":
    main()