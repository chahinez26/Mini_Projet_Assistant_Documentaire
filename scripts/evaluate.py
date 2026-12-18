"""Compare RAG vs LLM seul sur les 15 questions de test."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.rag_pipeline import answer as rag_answer, REFUSAL
from src.baseline import answer_llm_alone


def main():
    df = pd.read_csv(Config.QUESTIONS_PATH)
    rows = []
    for _, row in df.iterrows():
        q = row["question"]
        cat = row.get("categorie", "")
        rag = rag_answer(q)
        llm = answer_llm_alone(q)
        rows.append(
            {
                "id": row.get("id", ""),
                "categorie": cat,
                "question": q,
                "rag_answer": rag["answer"],
                "rag_refused": rag["refused"],
                "rag_sources": ", ".join(s["source"] for s in rag["sources"]),
                "llm_alone_answer": llm,
            }
        )
        print(f"[{row.get('id', '')}] {cat:20s} | RAG refusé={rag['refused']} | {q[:60]}")

    out = Path("evaluation_results.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"\n✅ Résultats écrits dans {out}")


if __name__ == "__main__":
    main()