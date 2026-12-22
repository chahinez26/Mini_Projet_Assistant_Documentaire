"""
Assistant documentaire universitaire
Interface Streamlit modernisée — backend RAG conservé.
"""

import html
import re
from collections import defaultdict

import streamlit as st

from src.config import Config
from src.rag_pipeline import answer
from src.baseline import answer_llm_alone
from src.vectorstore import get_vectorstore


# ---------------------------------------------------------------------
# Configuration de la page — doit être le premier appel Streamlit
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Assistant documentaire | Université X",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Préchargement de la base vectorielle
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement de la base documentaire...")
def load_vectorstore():
    return get_vectorstore()


try:
    load_vectorstore()
    index_available = True
except Exception as exc:
    index_available = False
    index_error = str(exc)


# ---------------------------------------------------------------------
# Identité visuelle
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #14243A;
        --blue: #315E91;
        --blue-light: #EAF1F8;
        --text: #243247;
        --muted: #718096;
        --border: #E3E9F0;
        --surface: #FFFFFF;
        --background: #F5F7FA;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--text);
    }

    .stApp { background: var(--background); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 2rem; }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 0.35rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 0.35rem !important;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0 0 24px 0;
        margin-top: -0.35rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 24px;
    }
    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--navy);
        color: white;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 17px;
        letter-spacing: -1px;
    }
    .brand-name {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 15px;
        font-weight: 800;
        line-height: 1.25;
    }
    .brand-subtitle {
        color: var(--muted);
        font-size: 11px;
        margin-top: 3px;
    }

    .eyebrow {
        color: var(--blue);
        text-transform: uppercase;
        letter-spacing: 1.7px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .page-title {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: clamp(27px, 3vw, 38px);
        line-height: 1.2;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin: 0;
    }
    .page-description {
        color: var(--muted);
        font-size: 15px;
        line-height: 1.7;
        max-width: 760px;
        margin-top: 12px;
    }
    .top-line {
        height: 1px;
        background: var(--border);
        margin: 26px 0 25px 0;
    }

    .status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
        margin-top: 22px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        border: 1px solid var(--border);
        background: #FFFFFF;
        color: #526176;
        padding: 7px 11px;
        border-radius: 7px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #26966D;
        display: inline-block;
    }

    .section-heading {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 17px;
        font-weight: 800;
        margin: 0 0 12px 0;
    }
    .section-caption {
        color: var(--muted);
        font-size: 13px;
        margin-top: -5px;
        margin-bottom: 16px;
    }

    .panel {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px 24px;
        margin: 12px 0 18px 0;
        box-shadow: 0 3px 12px rgba(25, 42, 62, 0.035);
    }
    .answer-label {
        color: var(--blue);
        text-transform: uppercase;
        letter-spacing: 1.3px;
        font-size: 10px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .answer-text {
        color: #26364B;
        font-size: 15px;
        line-height: 1.85;
        white-space: normal;
    }
    .refusal-panel {
        background: #FFF8F7;
        border: 1px solid #F0D8D4;
        border-left: 4px solid #C56B5D;
        border-radius: 10px;
        padding: 18px 20px;
        color: #783F38;
        line-height: 1.7;
    }

    /* --- Métadonnées du modèle utilisé --- */
    .result-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin: 0 0 16px 0;
    }
    .meta-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 7px;
        padding: 6px 10px;
        font-size: 12px;
        color: #526176;
        font-weight: 500;
    }
    .meta-pill strong {
        color: var(--navy);
        font-weight: 700;
        font-family: 'Manrope', sans-serif;
    }
    .meta-pill.model-active {
        background: var(--blue-light);
        border-color: #C5D8EC;
        color: var(--blue);
    }
    .meta-pill.model-active strong {
        color: var(--navy);
    }
    .sidebar-model-card {
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 8px;
    }
    .sidebar-model-label {
        color: var(--muted);
        font-size: 11px;
        margin-bottom: 4px;
    }
    .sidebar-model-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 13px;
        font-weight: 700;
        word-break: break-word;
    }

    .source-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 11px;
        padding: 15px 17px;
        margin: 9px 0;
    }
    .source-title {
        color: var(--navy);
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 5px;
    }
    .source-file {
        color: var(--muted);
        font-size: 11px;
        overflow-wrap: anywhere;
    }
    .passage-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin-bottom: 9px;
    }
    .tag {
        display: inline-block;
        color: #315E91;
        background: #EAF1F8;
        border-radius: 5px;
        padding: 4px 8px;
        font-size: 10px;
        font-weight: 700;
    }
    .score {
        color: #53647A;
        background: #F0F3F7;
        border-radius: 5px;
        padding: 4px 8px;
        font-size: 10px;
        font-weight: 600;
    }
    .extract {
        color: #59677A;
        background: #F8FAFC;
        border-left: 2px solid #B8C8D9;
        padding: 10px 13px;
        border-radius: 0 6px 6px 0;
        font-size: 12px;
        line-height: 1.7;
    }

    .metric-box {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 13px 15px;
        min-height: 76px;
    }
    .metric-name {
        color: var(--muted);
        font-size: 11px;
        margin-bottom: 5px;
    }
    .metric-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 19px;
        font-weight: 800;
    }

    .welcome-card {
        text-align: center;
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 38px 25px;
        margin: 6px 0 24px 0;
    }
    .welcome-title {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 20px;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .welcome-text {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.7;
    }

    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input {
        border: 1px solid #D7E0E9;
        border-radius: 9px;
        background: #FFFFFF;
        color: var(--text);
    }
    div[data-testid="stTextArea"] textarea:focus,
    div[data-testid="stTextInput"] input:focus {
        border-color: #6D91B8;
        box-shadow: 0 0 0 2px rgba(49, 94, 145, 0.10);
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 40px;
        transition: all .15s ease;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: var(--navy);
        color: white;
        border: 1px solid var(--navy);
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: var(--blue);
        border-color: var(--blue);
        color: white;
    }
    .stButton > button[kind="secondary"],
    .stButton > button[data-testid="stBaseButton-secondary"] {
        background: #FFFFFF;
        color: #43546A;
        border: 1px solid var(--border);
    }
    .stButton > button[kind="secondary"]:hover,
    .stButton > button[data-testid="stBaseButton-secondary"]:hover {
        border-color: #9FB4CA;
        color: var(--navy);
    }

    div[data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 10px;
    }
    .footer {
        border-top: 1px solid var(--border);
        margin-top: 45px;
        padding-top: 16px;
        color: #8A96A6;
        font-size: 11px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Fonctions utilitaires d'affichage
# ---------------------------------------------------------------------
def safe_html(value):
    """Échappe le contenu avant de l'insérer dans du HTML."""
    value = html.escape(str(value or ""))
    return re.sub(r"\n+", "<br>", value)


def render_source_document(source_file, title):
    return f"""
    <div class="source-card">
        <div class="source-title">{safe_html(title or source_file)}</div>
        <div class="source-file">{safe_html(source_file)}</div>
    </div>
    """


def render_passage_card(rank, score, section, excerpt):
    section_html = (
        f'<span class="tag">{safe_html(section)}</span>' if section else ""
    )
    try:
        score_text = f"{float(score):.4f}"
    except (TypeError, ValueError):
        score_text = str(score)

    return f"""
    <div class="source-card" style="margin-left:18px;">
        <div class="passage-meta">
            <span class="tag">Passage {rank}</span>
            {section_html}
            <span class="score">Similarité : {safe_html(score_text)}</span>
        </div>
        <div class="extract">{safe_html(excerpt)}</div>
    </div>
    """


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-name">{safe_html(label)}</div>
            <div class="metric-value">{safe_html(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_meta(result):
    """Affiche le modèle réellement utilisé par FreeLLMAPI + timings."""
    if not result:
        return

    requested = (result.get("model_used") or Config.FREELLM_MODEL or "auto")
    actual = result.get("actual_model")
    timings = result.get("timings") or {}

    if result.get("refused") and not actual:
        actual_html = (
            '<span class="meta-pill model-active">'
            '🤖 LLM : <strong>non appelé</strong> '
            '<span style="font-weight:400;">(refus avant génération)</span>'
            '</span>'
        )
    else:
        actual_display = actual or requested
        actual_html = (
            f'<span class="meta-pill model-active">'
            f'🤖 Modèle FreeLLMAPI : <strong>{safe_html(actual_display)}</strong>'
            f'</span>'
        )

    pills = [actual_html]

    if actual and str(actual).strip().lower() != str(requested).strip().lower():
        pills.append(
            f'<span class="meta-pill">Routage demandé : '
            f'<strong>{safe_html(requested)}</strong></span>'
        )

    if timings:
        total = timings.get("total")
        retrieve = timings.get("retrieve")
        llm = timings.get("llm")
        if total is not None:
            detail = []
            if retrieve is not None:
                detail.append(f"retrieval {retrieve} s")
            if llm is not None:
                detail.append(f"LLM {llm} s")
            detail_txt = f" ({' · '.join(detail)})" if detail else ""
            pills.append(
                f'<span class="meta-pill">⏱️ Total : '
                f'<strong>{safe_html(total)} s</strong>'
                f'<span style="font-weight:400;">{safe_html(detail_txt)}</span></span>'
            )

    st.markdown(
        '<div class="result-meta">' + "".join(pills) + "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# État de session
# ---------------------------------------------------------------------
defaults = {
    "query_input": "",
    "last_result": None,
    "last_query": "",
    "last_top_k": Config.TOP_K,
    "last_floor": Config.SIMILARITY_FLOOR,
    "last_model": Config.FREELLM_MODEL,
    "last_actual_model": None,
    "baseline_result": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


EXAMPLES = [
    "Puis-je m'inscrire après le 15 septembre ?",
    "Quelle est la part de l'évaluation continue dans la note finale ?",
    "Quels documents faut-il pour demander une bourse sociale ?",
    "Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?",
    "Combien d'appareils peuvent se connecter au Wi-Fi X-Campus ?",
    "Que faire si j'ai perdu l'accès à mon compte étudiant ?",
    "Quelle est la durée minimale d'un stage de licence ?",
    "La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?",
    "Puis-je emprunter 12 livres à la bibliothèque ?",
    "L'université peut-elle me demander mon mot de passe par courriel ?",
    "Que se passe-t-il si je suis absent à un examen sans justificatif ?",
    "Quand a lieu la session de rattrapage ?",
]


# ---------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">AD</div>
            <div>
                <div class="brand-name">Assistant documentaire</div>
                <div class="brand-subtitle">Portail universitaire</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Configuration")

    if st.button("Nouvelle conversation", use_container_width=True):
        for key in (
            "last_result",
            "last_query",
            "last_actual_model",
            "baseline_result",
            "query_input",
        ):
            st.session_state[key] = None if key != "query_input" else ""
        st.rerun()

    st.markdown("#### Paramètres de recherche")

    top_k = st.slider(
        "Nombre de passages (Top-k)",
        min_value=1,
        max_value=10,
        value=int(Config.TOP_K),
        help="Nombre de passages documentaires récupérés.",
    )

    floor = st.slider(
        "Seuil de similarité",
        min_value=0.0,
        max_value=0.4,
        value=float(Config.SIMILARITY_FLOOR),
        step=0.05,
        help="En dessous de ce seuil, la question peut être refusée.",
    )

    compare_baseline = st.checkbox(
        "Activer la comparaison avec un LLM seul",
        value=False,
        help="Compare la réponse RAG à une réponse générée sans consulter le corpus.",
    )

    # --- Affichage du dernier modèle FreeLLMAPI utilisé ---
    last_actual = st.session_state.get("last_actual_model")
    last_result = st.session_state.get("last_result")
    if last_actual or (last_result and last_result.get("refused")):
        st.markdown(
            '<div class="top-line" style="margin:18px 0 14px 0;"></div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Dernière requête")
        if last_actual:
            st.markdown(
                f"""
                <div class="sidebar-model-card">
                    <div class="sidebar-model-label">Modèle utilisé par FreeLLMAPI</div>
                    <div class="sidebar-model-value">{safe_html(last_actual)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif last_result and last_result.get("refused"):
            st.markdown(
                """
                <div class="sidebar-model-card">
                    <div class="sidebar-model-label">Modèle utilisé</div>
                    <div class="sidebar-model-value">Aucun appel LLM (refus niveau 1)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------
# En-tête principal
# ---------------------------------------------------------------------
st.markdown(
    '<h1 class="page-title">Assistant documentaire</h1>',
    unsafe_allow_html=True,
)

if not index_available:
    st.error(
        "La base documentaire n'a pas pu être chargée. "
        f"Vérifiez l'index vectoriel et la configuration. Détail : {index_error}"
    )


# ---------------------------------------------------------------------
# Bloc d'accueil — affiché AVANT la zone de question (si aucun résultat)
# ---------------------------------------------------------------------
if not st.session_state.get("last_result"):
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-title">Comment pouvons-nous vous aider ?</div>
            <div class="welcome-text">
                Posez une question sur les inscriptions, les examens, les bourses,
                les stages, la bibliothèque ou les services numériques.<br>
                Vous pouvez également choisir une question suggérée dans le panneau latéral.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Zone de question
# ---------------------------------------------------------------------
st.markdown('<div class="section-heading">Poser une question</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Formulez une question précise concernant les services et les règles universitaires.</div>',
    unsafe_allow_html=True,
)

with st.popover("Parcourir les questions suggérées", use_container_width=True):
    st.markdown("**Sélectionnez une question pour la reprendre dans le champ ci-dessous.**")
    suggestion_cols = st.columns(2)
    for index, example in enumerate(EXAMPLES):
        with suggestion_cols[index % 2]:
            if st.button(
                example,
                key=f"question_suggestion_{index}",
                use_container_width=True,
            ):
                st.session_state["query_input"] = example
                st.rerun()

with st.form("question_form", clear_on_submit=False):
    query = st.text_area(
        "Votre question",
        key="query_input",
        height=105,
        placeholder="Écrivez votre question ou choisissez une suggestion ci-dessus...",
        label_visibility="collapsed",
    )

    left, right = st.columns([1, 5])
    with left:
        submitted = st.form_submit_button(
            "Rechercher",
            type="primary",
            use_container_width=True,
        )
    with right:
        st.markdown(
            "<div style='padding-top:10px;color:#8290A1;font-size:12px;'>"
            "Vous pouvez modifier librement une suggestion ou saisir une nouvelle question."
            "</div>",
            unsafe_allow_html=True,
        )

query_clean = (query or "").strip()


# ---------------------------------------------------------------------
# Exécution du pipeline RAG
# ---------------------------------------------------------------------
if submitted:
    if not query_clean:
        st.warning("Veuillez saisir une question avant de lancer la recherche.")
    elif not index_available:
        st.error("La base documentaire est indisponible. La recherche ne peut pas démarrer.")
    else:
        try:
            with st.spinner("Analyse de la question et recherche dans les documents..."):
                result = answer(
                    query_clean,
                    k=top_k,
                    floor=floor,
                    model=Config.FREELLM_MODEL,
                )

            st.session_state["last_result"] = result
            st.session_state["last_query"] = query_clean
            st.session_state["last_top_k"] = top_k
            st.session_state["last_floor"] = floor
            st.session_state["last_model"] = Config.FREELLM_MODEL
            st.session_state["last_actual_model"] = result.get("actual_model")
            st.session_state["baseline_result"] = None

        except Exception as exc:
            message = str(exc)
            st.session_state["last_result"] = None
            st.session_state["last_query"] = ""
            st.session_state["last_actual_model"] = None
            st.session_state["baseline_result"] = None

            if "429" in message or "RateLimit" in message or "RESOURCE_EXHAUSTED" in message:
                st.warning(
                    "Le service de génération est temporairement saturé. "
                    "Patientez quelques instants, puis réessayez ou choisissez un autre modèle."
                )
            elif "Connection" in message or "refused" in message.lower():
                st.error(
                    "Le service FreeLLMAPI ne répond pas. Vérifiez qu'il est lancé "
                    f"et accessible à l'adresse `{Config.FREELLM_BASE_URL}`."
                )
            else:
                st.error(f"Une erreur est survenue pendant la génération : {message}")


# ---------------------------------------------------------------------
# Affichage de la réponse
# ---------------------------------------------------------------------
result = st.session_state.get("last_result")
last_query = st.session_state.get("last_query", "")

if result:
    st.markdown('<div class="top-line"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Résultat de la recherche</div>',
                unsafe_allow_html=True)

    # --- Bandeau avec le modèle FreeLLMAPI réellement utilisé + timings ---
    render_result_meta(result)

    if result.get("refused"):
        st.markdown(
            f'<div class="refusal-panel">{safe_html(result.get("answer"))}</div>',
            unsafe_allow_html=True,
        )
        if result.get("reason"):
            st.caption(f"Motif du refus : {result['reason']}")
    else:
        st.markdown(
            f"""
            <div class="panel">
                <div class="answer-text">{safe_html(result.get("answer"))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sources documentaires regroupées par fichier
    sources = result.get("sources") or []
    if sources:
        grouped_sources = defaultdict(list)
        for source in sources:
            grouped_sources[source.get("source", "Document non identifié")].append(source)

        st.markdown('<div class="top-line"></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-heading">Sources documentaires '
            f'<span style="color:#8290A1;font-size:13px;font-weight:500;">'
            f'({len(grouped_sources)} document(s), {len(sources)} passage(s))'
            f'</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-caption">Documents et extraits utilisés pour construire la réponse.</div>',
            unsafe_allow_html=True,
        )

        for source_file, passages in grouped_sources.items():
            first = passages[0]
            title = first.get("titre") or source_file

            with st.expander(f"{title} — {len(passages)} passage(s)", expanded=False):
                st.markdown(
                    render_source_document(source_file, title),
                    unsafe_allow_html=True,
                )
                for passage in passages:
                    st.markdown(
                        render_passage_card(
                            passage.get("rank", "-"),
                            passage.get("score", "-"),
                            passage.get("section", ""),
                            passage.get("extrait", ""),
                        ),
                        unsafe_allow_html=True,
                    )
    elif not result.get("refused"):
        st.info("Aucune source documentaire n'a été retournée pour cette réponse.")

    # Comparaison avec le LLM seul, sans corpus
    if compare_baseline:
        st.markdown('<div class="top-line"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-heading">Comparaison : génération sans RAG</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-caption">Cette réponse est produite sans consulter les documents universitaires.</div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.get("baseline_result"):
            try:
                with st.spinner("Génération de la réponse sans corpus..."):
                    st.session_state["baseline_result"] = answer_llm_alone(last_query)
            except Exception as exc:
                st.error(f"Erreur pendant la comparaison : {exc}")

        baseline = st.session_state.get("baseline_result")
        if baseline:
            st.markdown(
                f"""
                <div class="panel">
                    <div class="answer-label">Réponse du LLM seul</div>
                    <div class="answer-text">{safe_html(baseline)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.warning(
                "Cette réponse n'utilise pas le corpus documentaire. "
                "Elle peut contenir des informations non vérifiées ou incorrectes."
            )


# ---------------------------------------------------------------------
# Pied de page
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Assistant documentaire universitaire · Système de recherche augmentée par génération (RAG)
    </div>
    """,
    unsafe_allow_html=True,
)