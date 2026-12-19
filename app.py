"""Assistant documentaire Université X — Interface Streamlit (version complète et corrigée).

Fonctionnalités :
- RAG Gemini 3.8 Flash avec citations et refus explicite
- Sources regroupées par document (pas de doublon)
- Timings détaillés (retrieval / LLM / total)
- Comparaison optionnelle avec Groq/OpenRouter (chargé uniquement au clic)
- Comparaison optionnelle avec un LLM sans corpus (baseline mise en cache)
- Bouton « Nouvelle session » qui vide l'affichage sans toucher au vectorstore
"""

import html
import re
from collections import defaultdict

import streamlit as st

from src.config import Config
from src.rag_pipeline import answer, answer_groq
from src.baseline import answer_llm_alone
from src.vectorstore import get_vectorstore

# Précharge l'index et le modèle d'embedding une seule fois (lru_cache dans vectorstore)
get_vectorstore()

# -----------------------------------------------------------------------------
# Configuration de la page
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Assistant Documentaire — Université X",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CSS custom (header bleu, cartes, bouton primaire bleu, etc.)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
            padding: 2rem 2rem 1.5rem 2rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 6px 24px rgba(30, 58, 138, 0.25);
        }
        .main-header h1 { margin: 0; font-size: 1.9rem; font-weight: 700; }
        .main-header p  { margin: .4rem 0 0 0; opacity: .92; font-size: 1rem; }

        .answer-ok {
            background: #f0fdf4;
            border-left: 5px solid #22c55e;
            padding: 1rem 1.2rem;
            border-radius: 10px;
            font-size: 1.02rem;
            line-height: 1.6;
        }
        .answer-refused {
            background: #fef2f2;
            border-left: 5px solid #ef4444;
            padding: 1rem 1.2rem;
            border-radius: 10px;
            color: #7f1d1d;
            font-size: 1.02rem;
        }
        .source-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: .7rem;
        }
        .source-tag {
            display: inline-block;
            background: #dbeafe;
            color: #1e40af;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: .78rem;
            font-weight: 600;
            margin-right: .5rem;
        }
        .score-badge {
            display: inline-block;
            background: #e0e7ff;
            color: #3730a3;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: .78rem;
            font-weight: 600;
        }
        .extract-quote {
            background: #ffffff;
            border-left: 3px solid #94a3b8;
            padding: .6rem .9rem;
            margin-top: .5rem;
            font-family: 'Georgia', serif;
            font-size: .93rem;
            color: #334155;
        }
        /* Bouton primaire (Rechercher) en bleu */
        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
            color: #ffffff;
            border: none;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.30);
            transition: all .15s ease;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
            box-shadow: 0 6px 18px rgba(30, 58, 138, 0.40);
            transform: translateY(-1px);
        }
        div.stButton > button[kind="primary"]:active,
        div.stButton > button[data-testid="stBaseButton-primary"]:active {
            transform: translateY(0);
            box-shadow: 0 2px 8px rgba(30, 58, 138, 0.30);
        }
        div.stButton > button[kind="primary"]:focus,
        div.stButton > button[data-testid="stBaseButton-primary"]:focus {
            outline: none;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.35);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers d'affichage
# -----------------------------------------------------------------------------
def clean_html(text: str) -> str:
    """Échappe le HTML et remplace les sauts de ligne par <br>."""
    s = html.escape(str(text or ""))
    s = re.sub(r"\n+", "<br>", s)
    return s.strip()


def render_source_document(source_file: str, titre: str) -> str:
    """En-tête de carte pour un document (une seule fois par fichier)."""
    safe_titre = clean_html(titre or source_file)
    safe_source = clean_html(source_file)
    return (
        f'<div class="source-card" style="margin-bottom:.6rem;">'
        f'<div style="font-weight:700;color:#0f172a;font-size:1.05rem;">📄 {safe_titre}</div>'
        f'<div style="color:#475569;font-size:.88rem;margin-top:.2rem;">'
        f'<code>{safe_source}</code></div>'
        f'</div>'
    )


def render_passage_card(rank: int, score: float, section: str, extrait: str) -> str:
    """Carte pour un passage individuel (source N + extrait)."""
    safe_section = clean_html(section)
    safe_extrait = clean_html(extrait)
    section_part = f" · 📑 {safe_section}" if safe_section else ""
    return (
        f'<div class="source-card" style="margin-left:1rem;margin-bottom:.6rem;">'
        f'<span class="source-tag">Source {rank}</span> '
        f'<span class="score-badge">score {score}</span>'
        f'{section_part}'
        f'<div class="extract-quote">« {safe_extrait}… »</div>'
        f'</div>'
    )


# -----------------------------------------------------------------------------
# État de session (initoalisation des variables)
# -----------------------------------------------------------------------------
if "query_input" not in st.session_state:
    st.session_state["query_input"] = ""
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_query" not in st.session_state:
    st.session_state["last_query"] = ""
if "last_top_k" not in st.session_state:
    st.session_state["last_top_k"] = Config.TOP_K
if "last_floor" not in st.session_state:
    st.session_state["last_floor"] = Config.SIMILARITY_FLOOR
if "groq_result" not in st.session_state:
    st.session_state["groq_result"] = None
if "baseline_result" not in st.session_state:
    st.session_state["baseline_result"] = None
if "last_provider" not in st.session_state:
    st.session_state["last_provider"] = Config.DEFAULT_PROVIDER

# -----------------------------------------------------------------------------
# En-tête
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Assistant Documentaire — Université X</h1>
        <p>Posez vos questions sur les inscriptions, examens, bourses, stages,
        bibliothèque, vie étudiante et ressources numériques.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Sidebar : paramètres + exemples
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    provider = st.radio(
        "🤖 Modèle LLM",
        options=[Config.PROVIDER_GEMINI, Config.PROVIDER_OPENROUTER],
        format_func=lambda p: Config.PROVIDER_LABELS[p],
        index=[Config.PROVIDER_GEMINI, Config.PROVIDER_OPENROUTER].index(
            Config.DEFAULT_PROVIDER
        ),
        help="Choisis le modèle qui génère la réponse. Le retrieval est identique.",
        key="provider_choice",
    )
    st.markdown("---")
    if st.button("🧹 Nouvelle session", use_container_width=True, key="btn_reset_session"):
        # Efface uniquement l'état d'affichage — le vectorstore n'est PAS touché
        for key in [
            "last_result", "last_query", "last_top_k", "last_floor",
            "groq_result", "baseline_result",
            "query_input",
        ]:
            st.session_state.pop(key, None)
        st.rerun()

    top_k = st.slider(
        "Passages récupérés (top-k)",
        1, 10, Config.TOP_K,
        help="Nombre de passages candidats interrogés dans la base vectorielle.",
    )
    floor = st.slider(
        "Plancher de similarité",
        0.0, 0.4, Config.SIMILARITY_FLOOR, 0.05,
        help="Score cosine minimum. En dessous → refus (question hors sujet).",
    )
    compare_baseline = st.checkbox(
        "🔬 Comparer avec un LLM sans corpus",
        value=False,
        help="Affiche la réponse du LLM seul (sans RAG) pour illustrer les hallucinations.",
    )

    st.markdown("---")
    st.markdown("### 💡 Questions de test")

    examples = [
        "Puis-je m'inscrire après le 15 septembre ?",
        "Quelle est la part de l'évaluation continue dans la note finale ?",
        "Quels documents faut-il pour demander une bourse sociale ?",
        "Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?",
        "Combien d'appareils peuvent se connecter au Wi-Fi X-Campus ?",
        "Que faire si j'ai perdu l'accès à mon compte étudiant ?",
        "Quelle est la durée minimale d'un stage de licence ?",
        "La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?",
        "Un étudiant salarié avec un revenu familial inférieur à 15 000 dinars peut-il demander une aide complémentaire ?",
        "Puis-je emprunter 12 livres à la bibliothèque ?",
        "L'université peut-elle me demander mon mot de passe par courriel ?",
        "Que se passe-t-il si je suis absent à un examen sans justificatif ?",
        "Quand a lieu la session de rattrapage ?",
        "Quelle est la politique de l'université concernant les fusées étudiantes ?",  # hors sujet
        "Puis-je obtenir une bourse si mon justificatif de revenu manque ?",
    ]
    for i, ex in enumerate(examples):
        if st.button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state["query_input"] = ex

    st.markdown("---")
    st.caption(
        f"**Modèle LLM** : `{Config.LLM_MODEL}`\n\n"
        f"**Endpoint** : `{Config.LLM_BASE_URL}`\n\n"
        f"**Embeddings** : `{Config.EMBEDDING_MODEL.split('/')[-1]}`"
    )


# -----------------------------------------------------------------------------
# Zone de saisie
# -----------------------------------------------------------------------------
query = st.text_area(
    "📝 Votre question",
    key="query_input",
    height=90,
    placeholder="Ex. : Puis-je m'inscrire après le 15 septembre ?",
)
query_clean = (query or "").strip()

col_a, col_b = st.columns([1, 5])
with col_a:
    submitted = st.button(
        "🔍 Rechercher",
        type="primary",
        use_container_width=True,
    )
with col_b:
    st.caption(
        "L'assistant répond uniquement à partir du corpus officiel et refuse "
        "explicitement les questions hors sujet."
    )


# -----------------------------------------------------------------------------
# Traitement de la nouvelle requête
# -----------------------------------------------------------------------------
if submitted and query_clean:
    try:
        with st.spinner("Recherche dans le corpus et génération de la réponse…"):
            result = answer(query_clean, k=top_k, floor=floor, provider=provider)

        st.session_state["last_result"] = result
        st.session_state["last_query"] = query_clean
        st.session_state["last_top_k"] = top_k
        st.session_state["last_floor"] = floor
        st.session_state["last_provider"] = provider
        st.session_state["groq_result"] = None
        st.session_state["baseline_result"] = None

    except Exception as e:
        msg = str(e)

        # On efface l'ancien résultat pour ne pas afficher une réponse obsolète
        st.session_state["last_result"] = None
        st.session_state["last_query"] = ""
        st.session_state["groq_result"] = None
        st.session_state["baseline_result"] = None

        if "429" in msg or "RateLimit" in msg or "RESOURCE_EXHAUSTED" in msg:
            st.warning(
                "⏳ Le quota gratuit de Gemini est temporairement atteint (429). "
                "Patiente 60 secondes puis réessaie — ou clique sur "
                "🧹 Nouvelle session pour repartir à zéro."
            )
        else:
            st.error(f"Erreur lors de la génération : {msg}")

elif submitted and not query_clean:
    st.warning("Merci de saisir une question.")


# -----------------------------------------------------------------------------
# Affichage du dernier résultat
# -----------------------------------------------------------------------------
result = st.session_state["last_result"]
last_query = st.session_state["last_query"]

if result:
    # --- Question ---
    st.markdown("#### 📌 Question")
    st.info(last_query)

    # --- Réponse ---
    st.markdown("#### ✅ Réponse")
    if result["refused"]:
        st.markdown(
            f'<div class="answer-refused">🚫 {clean_html(result["answer"])}</div>',
            unsafe_allow_html=True,
        )
        if result.get("reason"):
            st.caption(f"Motif du refus : {result['reason']}")
    else:
        st.markdown(
            f'<div class="answer-ok">{clean_html(result["answer"])}</div>',
            unsafe_allow_html=True,
        )

    # --- Sources regroupées par document ---
    if result["sources"]:
        n_docs = len({s["source"] for s in result["sources"]})
        st.markdown(
            f"#### 📚 Sources utilisées ({n_docs} document(s), "
            f"{len(result['sources'])} passage(s))"
        )

        grouped = defaultdict(list)
        for s in result["sources"]:
            grouped[s["source"]].append(s)

        for source_file, passages in grouped.items():
            first = passages[0]
            st.markdown(
                render_source_document(source_file, first.get("titre") or source_file),
                unsafe_allow_html=True,
            )
            for s in passages:
                st.markdown(
                    render_passage_card(
                        s["rank"], s["score"], s.get("section", ""), s["extrait"]
                    ),
                    unsafe_allow_html=True,
                )

    if "timings" in result:
      t = result["timings"]
      label = Config.PROVIDER_LABELS.get(result.get("provider", "gemini"), "LLM")
      st.caption(
        f"⏱️ **{label} (RAG)** — Retrieval : {t['retrieve']} s · "
        f"LLM : {t['llm']} s · Total : {t['total']} s"
      )
    # --- Baseline (LLM seul, sans corpus) — calculée une seule fois ---
    if compare_baseline:
        st.markdown("---")
        st.markdown("#### 🔬 Comparaison : LLM seul (sans corpus)")

        if not st.session_state.get("baseline_result"):
            try:
                with st.spinner("Interrogation du LLM seul…"):
                    st.session_state["baseline_result"] = answer_llm_alone(last_query)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RateLimit" in msg or "RESOURCE_EXHAUSTED" in msg:
                    st.warning(
                        "⏳ Quota Gemini atteint pour le LLM seul (429). "
                        "Patiente 60 secondes."
                    )
                else:
                    st.error(f"Erreur LLM seul : {msg}")

        if st.session_state.get("baseline_result"):
            st.warning(st.session_state["baseline_result"])
            st.caption(
                "⚠️ Ce mode **n'utilise pas le corpus**. Le LLM peut inventer des "
                "informations, des dates ou des règles — c'est précisément ce que le RAG évite."
            )

    # -------------------------------------------------------------------------
    # Comparaison avec l'AUTRE provider (celui non sélectionné dans la sidebar)
    # -------------------------------------------------------------------------
    other_provider = (
        Config.PROVIDER_OPENROUTER
        if provider == Config.PROVIDER_GEMINI
        else Config.PROVIDER_GEMINI
    )
    other_label = Config.PROVIDER_LABELS[other_provider]

    st.markdown("---")
    st.markdown(f"#### ⚡ Comparer avec {other_label} (RAG)")

    if st.button(f"⚡ Comparer avec {other_label}", key="btn_compare_other"):
        key_missing = (
            other_provider == Config.PROVIDER_OPENROUTER and not Config.GROQ_API_KEY
        ) or (
            other_provider == Config.PROVIDER_GEMINI and not Config.LLM_API_KEY
        )
        if key_missing:
            st.error(
                f"⚠️ Clé API manquante pour {other_label}. "
                "Vérifie ton fichier `.env`."
            )
        else:
            try:
                with st.spinner(f"Interrogation de {other_label} (RAG)…"):
                    other_res = answer(
                        last_query,
                        k=st.session_state["last_top_k"],
                        floor=st.session_state["last_floor"],
                        provider=other_provider,
                    )
                    st.session_state["groq_result"] = other_res
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RateLimit" in msg:
                    st.warning(
                        "⏳ Le provider est temporairement saturé (429). "
                        "Attends 30 à 60 secondes puis réessaie."
                    )
                else:
                    st.error(f"Erreur lors de l'appel {other_label} : {msg}")

    # --- Affichage du résultat alternatif s'il existe ---
    other_res = st.session_state.get("groq_result")
    if other_res:
        st.markdown("##### ⏱️ Comparaison des temps de réponse")

        main_total = result.get("timings", {}).get("total", 0.0)
        other_total = other_res.get("timings", {}).get("total", 0.0)
        main_label = Config.PROVIDER_LABELS.get(result.get("provider"), "LLM")
        other_label_res = Config.PROVIDER_LABELS.get(
            other_res.get("provider"), other_label
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(f"{main_label} (RAG)", f"{main_total:.2f} s")
        with c2:
            st.metric(f"{other_label_res} (RAG)", f"{other_total:.2f} s")
        with c3:
            if main_total and other_total:
                if other_total < main_total:
                    st.metric(
                        f"Gain {other_label_res}",
                        f"−{main_total - other_total:.2f} s",
                        delta_color="inverse",
                    )
                else:
                    st.metric(
                        f"Gain {main_label}",
                        f"−{other_total - main_total:.2f} s",
                        delta_color="inverse",
                    )
            else:
                st.metric("Gain", "—")

        g_t = other_res.get("timings", {})
        st.caption(
            f"**{main_label} détail** — Retrieval : "
            f"{result.get('timings', {}).get('retrieve', 0)} s · "
            f"LLM : {result.get('timings', {}).get('llm', 0)} s\n\n"
            f"**{other_label_res} détail** — Retrieval : "
            f"{g_t.get('retrieve', 0)} s · LLM : {g_t.get('llm', 0)} s"
        )

        st.markdown(f"##### 📝 Réponse {other_label_res} (RAG)")
        if other_res.get("refused"):
            st.error(other_res["answer"])
        else:
            st.success(other_res["answer"])

        st.caption(
            "ℹ️ Les deux providers utilisent le **même retrieval** : les sources "
            "sont identiques, seule la génération diffère."
        )
elif not submitted:
    st.info(
        "👋 Posez une question ci-dessus ou cliquez sur un exemple dans la "
        "barre latérale pour commencer."
    )