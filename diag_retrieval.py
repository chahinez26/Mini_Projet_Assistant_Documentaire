"""Affiche les scores bruts du retrieval pour une question."""
from src.vectorstore import get_vectorstore
from src.config import Config

question = "Quelle est la durée minimale d'un stage de licence ?"

vs = get_vectorstore()
raw = vs.similarity_search_with_relevance_scores(question, k=10)

print(f"Seuil actuel dans Config : {Config.SIMILARITY_THRESHOLD}")
print(f"Passages récupérés : {len(raw)}\n")

for i, (doc, score) in enumerate(raw, 1):
    m = doc.metadata
    flag = "✅" if score >= Config.SIMILARITY_THRESHOLD else "❌"
    print(f"[{i}] {flag} score={score:.3f} | {m.get('document_id','?')} | {m['source']} | §{m.get('section','')}")
    print("    ", doc.page_content[:180].replace("\n", " "))