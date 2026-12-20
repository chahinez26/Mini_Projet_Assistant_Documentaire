---
{
  "id": "file_1y6i3sps",
  "filetype": "document",
  "filename": "README_FreeLLMAPI_Windows",
  "created_at": "2026-12-20T00:55:26.378Z",
  "updated_at": "2026-12-20T01:10:39.597Z",
  "meta": {
    "location": "/"
  }
}
---
# Guide FreeLLMAPI — Windows (version optimisée)

Ce guide résume l'installation et la configuration de **FreeLLMAPI** sur Windows pour le projet RAG. Il ne remplace pas la documentation officielle mais couvre le strict nécessaire.

> **À retenir en 30 secondes**
>
> - FreeLLMAPI est une **passerelle locale** qui regroupe plusieurs fournisseurs LLM derrière une **unique API compatible OpenAI**.
> - Pour l'**app desktop Windows**, la Base URL est `http://127.0.0.1:31415/v1` (port `31415` par défaut).
> - Pour une installation **serveur / Docker**, c'est `http://localhost:3001/v1`.
> - La **clé unifiée** se récupère dans le dashboard → **Keys** → en-tête de page.
> - FreeLLMAPI **ne supprime pas** les quotas gratuits : chaque fournisseur garde ses limites.

---

## 1. Installation (Windows)

### Option A — Microsoft Store (recommandée, plus simple)

1. Ouvrir le Microsoft Store et rechercher **FreeLLMAPI**.
2. Installer l'application (version signée, mises à jour automatiques).
3. Lancer FreeLLMAPI : l'app démarre un service local sur `127.0.0.1:31415`.

### Option B — Installeur depuis les Releases

1. Aller sur https://github.com/tashfeenahmed/freellmapi/releases/latest
2. Télécharger soit :
   - `FreeLLMAPI-Setup-<version>.exe` (installeur avec auto-update), soit
   - `FreeLLMAPI-<version>-win.zip` (version portable : dézipper et lancer `FreeLLMAPI.exe`).
3. Si SmartScreen affiche un avertissement (binaire non signé), vérifier le hash SHA-256 publié dans la release avant de continuer.

> **Port** : l'app desktop utilise `31415` par défaut. Si tu le modifies dans l'app, pense à mettre à jour `FREELLM_BASE_URL` dans le `.env` du projet RAG.

---

## 2. Ajouter les fournisseurs LLM

1. Ouvrir le dashboard FreeLLMAPI (app desktop ou `http://127.0.0.1:31415`).
2. Aller dans **Keys** → **Add key** / **Providers**.
3. Pour chaque fournisseur utilisé, créer une clé sur son site officiel puis la coller dans FreeLLMAPI :

| Fournisseur | Où créer la clé |
| :--- | :--- |
| Google Gemini | https://aistudio.google.com/app/apikey |
| Groq | https://console.groq.com/keys |
| OpenRouter | https://openrouter.ai/keys |
| Mistral AI | https://console.mistral.ai/ |

4. Vérifier que chaque clé est **activée / valide** dans l'interface (bouton *Test* si disponible).
5. Ajuster la **Fallback Chain** : c'est l'ordre dans lequel FreeLLMAPI essaie les modèles/provider lorsque `model="auto"` est utilisé.

> ⚠️ Ne jamais coller une clé API dans un dépôt Git, un README public ou une capture d'écran.

---

## 3. Récupérer la clé unifiée

Deux types de clés à ne pas confondre :

- **Clés fournisseurs** (Gemini, Groq, OpenRouter, Mistral…) : servent à FreeLLMAPI pour appeler les services externes.
- **Clé unifiée FreeLLMAPI** : sert à **ton application Python** pour appeler le serveur local. C'est **celle-ci** qu'il faut mettre dans `.env`.

**Où la trouver** : dashboard → **Keys** → en-tête de la page → **Copy unified API key** (elle commence généralement par `freellmapi-...`). Elle est aussi accessible depuis le popover de la barre système (tray) de l'app desktop.

---

## 4. Configuration côté projet RAG

Dans le fichier `.env` à la racine du projet :

```env
FREELLM_BASE_URL=http://127.0.0.1:31415/v1
FREELLM_API_KEY=freellmapi-...ta_cle_unifiee...
FREELLM_MODEL=auto
FREELLM_COMPARE_MODEL=auto
```

> \
> `model="auto"` laisse FreeLLMAPI choisir un modèle disponible selon la Fallback Chain. On peut aussi forcer un ID précis (ex. `gemini-2.5-flash`, `llama-3.3-70b`) — la liste complète est visible dans le dashboard → **Models**, ou sur <https://freellmapi.co/models>.

---

## **5. Vérification rapide avant de lancer l'application**

### **Test avec** `curl` **(PowerShell)**

powershell

```
curl.exe http://127.0.0.1:31415/v1/models `
  -H "Authorization: Bearer freellmapi-...ta_cle_unifiee..."
```

Attendu : une réponse JSON avec la liste des modèles. Si tu obtiens `Invalid API key`, la clé unifiée est mauvaise ou absente.

### **Test Python minimal**

python

```
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:31415/v1",
    api_key="freellmapi-...ta_cle_unifiee...",
)

resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Réponds en 3 mots : bonjour"}],
)
print(resp.choices[0].message.content)
```

Attendu : une réponse courte en quelques secondes.

---

## **6. Pièges à éviter**

| **Piège** | **Correction** |
| --- | --- |
| Utiliser `http://127.0.0.1:31415/models/chat` comme Base URL | C'est une **interface UI**. La Base URL est `http://127.0.0.1:31415/v1`. |
| Utiliser le port `3001` avec l'app desktop | `3001` est réservé aux installations serveur/Docker. Desktop = `31415` (sauf modification). |
| Mettre une clé fournisseur (Gemini, OpenRouter…) dans `.env` du projet | Le projet doit utiliser la **clé unifiée** FreeLLMAPI. |
| Oublier `/v1` dans la Base URL | Le client OpenAI ajoute `/chat/completions` à la Base URL ; sans `/v1`, erreur `404`. |
| Croire que FreeLLMAPI supprime les quotas | Chaque fournisseur garde ses limites gratuites ; FreeLLMAPI ne fait que les agréger et basculer en cas d'échec. |

---

## **7. Références utiles**

- Dépôt GitHub : <https://github.com/tashfeenahmed/freellmapi>

- Releases Windows : <https://github.com/tashfeenahmed/freellmapi/releases/latest>

- Documentation d'installation : <https://github.com/tashfeenahmed/freellmapi/blob/main/docs/en/install/01-install.md>

- Clients OpenAI-compatibles (LangChain, etc.) : <https://github.com/tashfeenahmed/freellmapi/blob/main/docs/en/clients/01-agent-clients.md>

- Catalogue des modèles : <https://freellmapi.co/models>

---

✅ **Fin du guide** — Une fois la clé unifiée collée dans `.env` et le test `curl`/Python validé, lancer `streamlit run .\app.py` depuis la racine du projet.