"""Baseline : LLM seul, sans contrainte de corpus. Sert à la comparaison."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from .rag_pipeline import get_llm

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu es un assistant de l'Université X. Réponds à la question de l'étudiant.",
        ),
        ("human", "{question}"),
    ]
)


def answer_llm_alone(question: str) -> str:
    chain = PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({"question": question}).strip()