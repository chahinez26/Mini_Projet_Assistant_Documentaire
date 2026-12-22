---
{
  "id": "file_zls4a39h",
  "filetype": "document",
  "filename": "README",
  "created_at": "2026-12-22T00:34:18.541Z",
  "updated_at": "2026-12-22T11:41:51.585Z",
  "meta": {
    "location": "/"
  }
}
---
# Assistant Documentaire — Université X

Mini-assistant documentaire basé sur le **RAG (Retrieval-Augmented Generation)**.\
Il répond aux questions des étudiants **uniquement à partir du corpus officiel** de l’Université X, cite ses sources et refuse explicitement les questions hors sujet.

---

## Vidéo de démonstration

---

## Fonctionnalités

- Recherche sémantique dans 10 documents officiels (`.md`)
- Affichage des sources récupérées : document, section (si disponible), extrait et score de similarité
- Citation des passages utilisés dans la réponse via `[Source N]` (pour les réponses fournies)
- Refus explicite des questions hors corpus : `Information non disponible dans les documents fournis.`
- Comparaison RAG vs LLM seul (sans corpus)
- Affichage métadonnées d'exécution : modèle réellement sélectionné par FreeLLMAPI (routage automatique) et le temps de réponse (retrieval / LLM / total)
- Bouton « Nouvelle conversation » sans réinitialiser la base vectorielle

---

## 🛠️ Stack technique

<table style="min-width: 160px;">
<colgroup><col style="min-width: 80px;"><col style="min-width: 80px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>Composant</p></th><th colspan="1" rowspan="1"><p>Technologie</p></th></tr><tr><td colspan="1" rowspan="1"><p>Interface</p></td><td colspan="1" rowspan="1"><p>Streamlit</p></td></tr><tr><td colspan="1" rowspan="1"><p>Orchestration</p></td><td colspan="1" rowspan="1"><p>LangChain (ChatOpenAI)</p></td></tr><tr><td colspan="1" rowspan="1"><p>Base vectorielle</p></td><td colspan="1" rowspan="1"><p>ChromaDB (cosine)</p></td></tr><tr><td colspan="1" rowspan="1"><p>Embeddings</p></td><td colspan="1" rowspan="1"><p><code>paraphrase-multilingual-MiniLM-L12-v2</code></p></td></tr><tr><td colspan="1" rowspan="1"><p>Passerelle LLM</p></td><td colspan="1" rowspan="1"><p><strong>FreeLLMAPI</strong> (routeur local compatible OpenAI)</p></td></tr><tr><td colspan="1" rowspan="1"><p>Modèle par défaut</p></td><td colspan="1" rowspan="1"><p><code>auto</code> (routage automatique parmi 22 modèles)</p></td></tr><tr><td colspan="1" rowspan="1"><p>Génération</p></td><td colspan="1" rowspan="1"><p>Streamlit + LangChain + FreeLLMAPI</p><p></p></td></tr></tbody>
</table>

## Principaux modèles disponibles via FreeLLMAPI

Ce projet utilise [**FreeLLMAPI**](https://github.com/tashfeenahmed/freellmapi), une passerelle locale open source compatible avec l'API OpenAI. Elle centralise plusieurs fournisseurs d'IA derrière une URL unique (`http://127.0.0.1:31415/v1`) et gère le routage automatique ainsi que le basculement en cas de limite atteinte.

### Fournisseurs configurés dans ce projet

Les clés API des quatre fournisseurs suivants ont été ajoutées dans le tableau de bord FreeLLMAPI :

| Fournisseur | Modèles principaux utilisés |
| :--- | :--- |
| **Google (AI Studio)** | Gemini 2.5 Flash, Gemini 3.x, .. |
| **Groq** | Llama 3.3, Llama 4, GPT-OSS, Qwen3, .. |
| **Mistral AI** | Large 3, Medium 3.5, Codestral, .. |
| **OpenRouter** | Modèles gratuits (`openrouter/free` et modèles `:free` disponibles) |

> **Au total, 22 modèles sont configurés dans FreeLLMAPI**

### Fonctionnement du routage

- `FREELLM_MODEL=auto` : FreeLLMAPI sélectionne automatiquement le meilleur modèle disponible selon la chaîne de fallback configurée (Google, Groq, Mistral, OpenRouter).
- **Forcer un modèle** : préciser un ID exact (ex. `gemini-2.5-flash`, `llama-3.3-70b-instruct`, `mistral-large-latest`). Le routage automatique est alors désactivé pour cette requête.

---

## 🚀 Installation rapide

```powershell
# 1. Cloner le projet
git clone https://github.com/chahinez26/Mini_Projet_Assistant_Documentaire.git
cd Mini_Projet_Assistant_Documentaire

# 2. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer les variables d'environnement
copy .env.example .env

# 5. Construire l'index vectoriel
python .\scripts\build_index.py

# 6. Lancer l'application
streamlit run .\app.py
```

📘 **Guide complet d'installation de FreeLLMAPI sur Windows** : voir `README_FreeLLMAPI_Windows.md`\
📘 **Guide d'installation du projet** : voir `GUIDE_INSTALLATION.md`

---

## **Structure du projet**

text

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
├── README_FreeLLMAPI_Windows.md
├── requirements.txt
└── .env.example
```