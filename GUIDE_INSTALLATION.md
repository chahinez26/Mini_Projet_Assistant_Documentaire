---
{
  "id": "file_iu3pokn8",
  "filetype": "document",
  "filename": "GUIDE_INSTALLATION",
  "created_at": "2026-12-18T00:06:46.018Z",
  "updated_at": "2026-12-18T00:14:49.065Z",
  "meta": {
    "location": "/"
  }
}
---
# 🎓 Guide d'installation et d'exécution — Assistant Documentaire (RAG)

Ce guide explique comment installer et exécuter le projet **Assistant Documentaire (RAG)** depuis zéro sous Windows.

Il accompagne chaque membre du groupe dans les différentes étapes :

- Clonage du dépôt GitHub.

- Création et configuration de l'environnement virtuel.

- Installation des dépendances.

- Configuration des clés API.

- Construction de l'index vectoriel.

- Lancement de l'application Streamlit.

---

## 1. Prérequis

Avant de commencer, assurez-vous d'avoir installé les outils suivants :

| Outil | Version | Remarque |
| :--- | :--- | :--- |
| **Python** | 3.10+ (3.11 ou 3.12 conseillés) | Vérifier avec `python --version` |
| **Git** | Dernière version | Pour cloner le dépôt |
| **Google AI Studio** | Compte gratuit | Pour obtenir une clé API Gemini |
| **OpenRouter** | Compte gratuit | Pour obtenir une clé API du deuxième modèle (comparaison) |

---

## 2. Cloner le projet et créer l'environnement virtuel

### 2.1. Cloner le dépôt GitHub

Ouvrez PowerShell ou le terminal de votre choix, puis exécutez :

```
git clone <URL_DU_REPO>
```

Accédez ensuite au dossier du projet :

```
cd Mini_Projet_Assistant_Documentaire
```

### 2.2. Créer l'environnement virtuel

Créez un environnement virtuel directement dans

> 💡 Dans VS Code : `Ctrl+Shift+P` → *Python: Select Interpreter* → choisir `.\llm_rag\Scrits\python.exe.` 

---

## **3. Configurer les clés API (**`.env`**)**

### **3.1 Obtenir les clés**

- **Gemini (Google AI Studio)** : <https://aistudio.google.com/apikey> → *Get API key* (commence par `AIza...`)

- **OpenRouter** : <https://openrouter.ai/keys> → *Create Key* (commence par `sk-or-v1-...`)

### **3.2 Créer le fichier** `.env` **à la racine**

Créer `Mini_Projet_Assistant_Documentaire\.env` avec **exactement** :

env

```
# --- LLM principal : Gemini ---
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=AIzaSy...votre_cle_gemini...
LLM_MODEL=gemini-3.8-flash
LLM_TEMPERATURE=0

# --- Second LLM (OpenRouter) pour comparaison ---
GROQ_BASE_URL=https://openrouter.ai/api/v1
GROQ_API_KEY=sk-or-v1-...votre_cle_openrouter...
GROQ_MODEL=openrouter/free
```

⚠️ **Règles strictes** :

- Pas de guillemets autour des valeurs

- Pas d'espaces avant/après le `=`

- Aucun commentaire en fin de ligne

- Le fichier s'appelle `.env` (attention à `.env.txt` sur Windows)

---

## **4. Vérifier la structure du projet**

text

```
Mini_Projet_Assistant_Documentaire/
├── chroma_db/                 (généré par build_index.py — ne pas commiter)
├── data/
│   ├── documents/             (10 fichiers .md du corpus)
│   ├── metadata.csv
│   └── questions_test.csv
├── llm_rag/                   (environnement virtuel — ne pas commiter)
├── scripts/
│   ├── build_index.py
│   ├── evaluate.py
│   ├── check_encoding.py
│   └── convert_utf8.py
├── src/
│   ├── baseline.py
│   ├── config.py
│   ├── embeddings.py
│   ├── loader.py
│   ├── rag_pipeline.py
│   └── vectorstore.py
├── .env                       (secrets — ne pas commiter)
├── .env.example               (modèle versionné)
├── .gitignore
├── app.py
├── diag_retrieval.py
├── GUIDE_INSTALLATION.md
├── README.md
└── requirements.txt
```

### **⚠️ Encodage des** `.md`

Sur Windows, les `.md` peuvent être en UTF-16 (ce qui fait planter le loader). Vérifier :

powershell

```
python .\scripts\check_encoding.py
```

Si un fichier est en UTF-16 :

powershell

```
python .\scripts\convert_utf8.py
```

Puis relancer `check_encoding.py` → tout doit être en `UTF-8`.

---

## **5. Construire l'index vectoriel**

powershell

```
python .\scripts\build_index.py
```

**Sortie attendue** :

text

```
→ Chargement des documents…
   10 documents chargés
→ Découpage en passages…
   ~49 passages créés
→ Création des embeddings + indexation Chroma…
✅ Index prêt dans 'chroma_db/'
```

> ⚠️ Si tu modifies le corpus ou le chunking, **supprime** `chroma_db/` avant de relancer :
>
> powershell
>
> ```
> Remove-Item -Recurse -Force .\chroma_db
> python .\scripts\build_index.py
> ```

---

## **6. Vérifier avant de lancer l'application**

### **6.1 Index vectoriel**

powershell

```
python -c "
from src.vectorstore import get_vectorstore
vs = get_vectorstore()
col = vs._collection
print('count :', col.count())
got = col.get(limit=1000, include=['metadatas'])
ids = sorted({(m or {}).get('document_id','?') for m in got['metadatas']})
print('document_id :', ids)
"
```

**Attendu** : `count : 49` et `['DOC-001', ..., 'DOC-010']`

### **6.2 Retrieval (question test)**

powershell

```
python .\diag_retrieval.py
```

**Attendu** : `Passages récupérés : > 0` avec `DOC-006` et `score ≈ 0.815` en tête.

### **6.3 Gemini**

powershell

```
python -c "from src.rag_pipeline import get_llm; print(get_llm().invoke('Réponds en 3 mots : bonjour').content)"
```

### **6.4 OpenRouter**

powershell

```
python -c "from src.rag_pipeline import get_groq_llm; print(get_groq_llm().invoke('Réponds en 3 mots : bonjour').content)"
```

---

## **7. Lancer l'application**

powershell

```
streamlit run .\app.py
```