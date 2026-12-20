import time
from src.config import Config
from src.rag_pipeline import get_llm

print("URL          :", Config.FREELLM_BASE_URL)
print("Modèle       :", Config.FREELLM_MODEL)
print("Clé présente :", bool(Config.FREELLM_API_KEY))

# get_llm() n'attend plus de provider, mais un nom de modèle ("auto" par défaut)
llm = get_llm()                        # → utilise Config.FREELLM_MODEL ("auto")

t = time.time()
r = llm.invoke("Réponds en 3 mots : bonjour")
print("Réponse      :", r.content)
print(f"Temps        : {time.time() - t:.2f} s")