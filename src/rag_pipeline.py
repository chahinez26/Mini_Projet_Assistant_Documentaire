"""Pipeline RAG contraint — LLM via endpoint OpenAI-compatible (Gemini)."""
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI          

from .config import Config
from .vectorstore import get_vectorstore

REFUSAL = "Information non disponible dans les documents fournis."

SYSTEM_PROMPT = """Tu es l'assistant documentaire officiel de l'Université X.
Tu réponds UNIQUEMENT à partir des extraits ci-dessous.

RÈGLES :
1. Réponds en français, de façon concise et factuelle.
2. Utilise exclusivement les informations présentes dans les extraits.
3. Cite tes sources avec [Source N] après chaque information.
4. Considère que « Université X », « Université-X », « X-Campus », « le campus » désignent la même université.
5. Ne refuse QUE si l'information demandée est réellement absente des extraits.
   Si un extrait répond partiellement ou avec des mots différents, réponds à partir de cet extrait.
6. Si l'information est absente, réponds EXACTEMENT :
   "{refusal}"
7. N'invente AUCUN chiffre, date ou règle qui ne serait pas dans les extraits.

EXTRAITS :
{context}"""

USER_PROMPT = "Question : {question}\n\nRéponse :"


def get_llm():
    return ChatOpenAI(
        model=Config.LLM_MODEL,
        base_url=Config.LLM_BASE_URL,
        api_key=Config.LLM_API_KEY,
        temperature=0,
        max_tokens=1500,          # laisse la place au thinking + à la réponse
        timeout=45,
        max_retries=2,
        reasoning_effort="low",   
    )

def format_context(chunks) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        titre = c.metadata.get("titre") or c.metadata["source"]
        section = c.metadata.get("section", "")
        header = f"[Source {i}] {titre} — {c.metadata['source']}"
        if section:
            header += f" (section : {section})"
        parts.append(f"{header}\n{c.page_content}\n")
    return "\n".join(parts)

def retrieve(
    question: str,
    k: int | None = None,
    floor: float | None = None,
    ratio: float | None = None,
):
    k = k or Config.TOP_K
    floor = Config.SIMILARITY_FLOOR if floor is None else floor
    ratio = Config.RELATIVE_RATIO if ratio is None else ratio

    vs = get_vectorstore()
    raw = vs.similarity_search_with_relevance_scores(question, k=k)
    if not raw:
        return []

    # --- Déduplication par chunk_id ET par contenu exact ---
    seen_ids = set()
    seen_txt = set()
    dedup = []
    for doc, score in raw:
        cid = doc.metadata.get("chunk_id", id(doc))
        txt = doc.page_content.strip()[:200]
        if cid in seen_ids or txt in seen_txt:
            continue
        seen_ids.add(cid)
        seen_txt.add(txt)
        dedup.append((doc, float(score)))
    raw = dedup
    # --------------------------------------------------------

    best = max(s for _, s in raw)
    if best < floor:
        return []

    cutoff = max(floor, best * ratio)
    return [(doc, s) for doc, s in raw if s >= cutoff]

def answer(question: str, k: int | None = None, floor: float | None = None) -> dict:

    t0 = time.time()
    hits = retrieve(question, k=k, floor=floor)
    t_retrieve = time.time() - t0

    if not hits:
        return {
            "answer": REFUSAL,
            "sources": [],
            "retrieved": [],
            "refused": True,
            "reason": f"Aucun passage pertinent (score < {Config.SIMILARITY_FLOOR}).",
            "timings": {
                "retrieve": round(t_retrieve, 2),
                "llm": 0.0,
                "total": round(t_retrieve, 2),
            },
        }

    chunks = [d for d, _ in hits]
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
    ).partial(refusal=REFUSAL)

    t1 = time.time()
    chain = prompt | get_llm() | StrOutputParser()
    response = chain.invoke(
        {"context": format_context(chunks), "question": question}
    ).strip()
    t_llm = time.time() - t1

    sources = [
        {
            "rank": i,
            "source": doc.metadata["source"],
            "document_id": doc.metadata.get("document_id", ""),
            "titre": doc.metadata.get("titre", ""),
            "section": doc.metadata.get("section", ""),
            "url": doc.metadata.get("url", ""),
            "score": round(score, 3),
            "extrait": doc.page_content.strip()[:500],
        }
        for i, (doc, score) in enumerate(hits, 1)
    ]

    return {
        "answer": response,
        "sources": sources,
        "retrieved": hits,
        "refused": response.strip().startswith(REFUSAL),
        "reason": None,
        "timings": {
            "retrieve": round(t_retrieve, 2),
            "llm": round(t_llm, 2),
            "total": round(t_retrieve + t_llm, 2),
        },
    }

def get_groq_llm():
    return ChatOpenAI(
        model=Config.GROQ_MODEL,
        base_url=Config.GROQ_BASE_URL,
        api_key=Config.GROQ_API_KEY,
        temperature=0,
        max_tokens=600,
        timeout=30,
        max_retries=1,   # évite les longues boucles de retry
    )

def answer_groq(question: str, k: int | None = None, floor: float | None = None) -> dict:
    """Pipeline RAG identique mais avec Groq comme générateur, avec timings."""
    t0 = time.time()
    hits = retrieve(question, k=k, floor=floor)
    t_retrieve = time.time() - t0

    if not hits:
        return {
            "answer": REFUSAL,
            "sources": [],
            "refused": True,
            "timings": {"retrieve": round(t_retrieve, 2), "llm": 0.0, "total": round(t_retrieve, 2)},
        }

    chunks = [d for d, _ in hits]
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
    ).partial(refusal=REFUSAL)

    t1 = time.time()
    chain = prompt | get_groq_llm() | StrOutputParser()
    response = chain.invoke(
        {"context": format_context(chunks), "question": question}
    ).strip()
    t_llm = time.time() - t1

    return {
        "answer": response,
        "sources": hits,
        "refused": response.strip().startswith(REFUSAL),
        "timings": {
            "retrieve": round(t_retrieve, 2),
            "llm": round(t_llm, 2),
            "total": round(t_retrieve + t_llm, 2),
        },
    }