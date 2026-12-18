---
{
  "id": "file_1tmtcaig",
  "filetype": "document",
  "filename": "README",
  "created_at": "2026-12-18T00:18:30.805Z",
  "updated_at": "2026-12-18T00:20:28.199Z",
  "meta": {
    "location": "/"
  }
}
---
# Assistant Documentaire — Université X (RAG)

Mini-assistant documentaire basé sur le **RAG (Retrieval-Augmented Generation)**.\
Il répond aux questions des étudiants **uniquement à partir du corpus officiel** de l’Université X, cite ses sources et refuse explicitement les questions hors sujet.

---

## Fonctionnalités

- Recherche sémantique dans 10 documents officiels (`.md`)
- Citations systématiques : document, section, extrait et score de similarité
- Refus explicite des questions hors corpus : `Information non disponible dans les documents fournis.`
- Affichage des temps de réponse (retrieval / LLM / total)
- Comparaison RAG vs LLM seul et comparaison Gemini vs OpenRouter
- Bouton « Nouvelle session » sans réinitialiser la base vectorielle

---

## Stack technique

| Composant | Technologie |
| --- | --- |
| Interface | Streamlit |
| Orchestration | LangChain |
| Base vectorielle | ChromaDB (cosine) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` |
| LLM principal | Gemini 3.8 Flash (Google AI Studio) |
| LLM comparaison | OpenRouter (`openrouter/free`) |

---

## Installation rapide

```powershell
# 1. Cloner le projet
git clone <URL_DU_REPO>
cd Mini_Projet_Assistant_Documentaire

# 2. Créer et activer l'environnement
python -m venv llm_rag
.\llm_rag\Scripts\Activate.ps1

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer les clés API
copy .env.example .env
# Renseigner LLM_API_KEY (Gemini) et GROQ_API_KEY (OpenRouter) dans .env

# 5. Construire l'index vectoriel
python .\scripts\build_index.py

# 6. Lancer l'application
streamlit run .\app.py
```

Guide détaillé : voir `GUIDE_INSTALLATION.md`.

## **Structure du projet**

```
Mini_Projet_Assistant_Documentaire/
├── data/
│   ├── documents/              # 10 documents .md du corpus
│   ├── metadata.csv
│   └── questions_test.csv
├── src/
│   ├── config.py               # Configuration centrale
│   ├── loader.py               # Chargement + découpage
│   ├── embeddings.py           # Embeddings multilingues
│   ├── vectorstore.py          # ChromaDB
│   ├── rag_pipeline.py         # Pipeline RAG + timings
│   └── baseline.py             # LLM seul (comparaison)
├── scripts/
│   ├── build_index.py          # Construction de l'index
│   ├── evaluate.py             # Évaluation sur 15 questions
│   ├── check_encoding.py       # Vérification encodage .md
│   └── convert_utf8.py         # Conversion UTF-8
├── app.py                      # Interface Streamlit
├── diag_retrieval.py           # Diagnostic du retrieval
├── GUIDE_INSTALLATION.md
├── requirements.txt
└── .env.example
```