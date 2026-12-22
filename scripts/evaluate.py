"""Évaluation RAG vs LLM seul : génération du fichier à annoter, puis résumé à partir des verdicts manuels.

ÉTAPE 1 — Interroger les deux systèmes et préparer le fichier à annoter :
```bash
python scripts/evaluate.py                 # RAG + LLM seul
python scripts/evaluate.py --no-baseline   # RAG seul
python scripts/evaluate.py --limit 3       # test rapide
```
→ `results/evaluation_results.csv`

ÉTAPE 2 — Annoter manuellement le CSV (Excel / LibreOffice) avec la grille ci-dessous.

ÉTAPE 3 — Calculer le tableau de résultats à partir des verdicts :
```bash
python scripts/evaluate.py --resume
```
→ `results/evaluation_summary.md`

GRILLE D'ÉVALUATION (comparer le SENS de la réponse avec la colonne `reponse_attendue`) :
- `correct` : mêmes informations essentielles que la réponse attendue (reformulation acceptée).
- `partiel` : une information essentielle manque ou est imprécise, sans contradiction.
- `incorrect` : contradiction, information fausse ou refus alors qu'une réponse existait.
- Question hors sujet : refus clair = correct ; réponse inventée = incorrect.

COLONNES DE VERDICT :
- `verdict_rag` : verdict manuel de la réponse du système RAG.
- `verdict_llm` : verdict manuel de la réponse du LLM seul.

VÉRIFICATIONS AUTOMATIQUES (objectives) :
- `rag_source_ok` : vérifie si le document attendu figure parmi les sources récupérées par le RAG.
- `rag_refused` : indique si le RAG a refusé de répondre.
- Temps de réponse de chaque système.
- Modèle effectivement utilisé par le RAG.
"""
import argparse
import csv
import statistics
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results"
CSV_PATH = OUT_DIR / "evaluation_results.csv"
VERDICTS = ("correct", "partiel", "incorrect")
COLONNES = [
    # 1. Question et réponse attendue
    "question_id",
    "type",
    "question",
    "reponse_attendue",
    "source_attendue",

    # 2. Résultats du RAG
    "rag_answer",
    "rag_refused",
    "rag_modele",
    "rag_document_ids",
    "rag_source_ok",
    "rag_sources",
    "rag_time_seconds",
    "rag_erreur",
    "verdict_rag",

    # 3. Résultats du LLM seul
    "llm_alone_answer",
    "llm_time_seconds",
    "llm_erreur",
    "verdict_llm",

    # 4. Commentaire
    "commentaire"
]


def load_questions(path):
    """Lire le CSV même si les réponses contiennent des virgules non protégées."""
    questions = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=",")
        next(reader, None)  # en-tête
        for row in reader:
            row = [value.rstrip(";").strip() for value in row]  # « ; » final
            if len(row) < 5:
                continue
            questions.append({
                "question_id": row[0],
                "question": row[1],
                "reponse_attendue": ", ".join(row[2:-2]).strip(),  # virgules internes à la réponse
                "source_attendue": row[-2],
                "type": row[-1],
            })
    return questions


def sauvegarder(rows):
    OUT_DIR.mkdir(exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES, delimiter=";")
        w.writeheader()
        w.writerows(rows)


# =====================================================================================================
# ÉTAPE 1 : interroger les systèmes
# =====================================================================================================
def appel_rag(question):
    from src.rag_pipeline import answer
    return answer(question)


def appel_llm_seul(question):
    from src.baseline import answer_llm_alone
    return answer_llm_alone(question)


def executer(args):
    try:
        from src.config import Config
    except RuntimeError as e:  # clé FreeLLMAPI absente
        sys.exit(str(e))
    if CSV_PATH.exists():
        CSV_PATH.unlink()

    rows = []
    for q in load_questions(Config.QUESTIONS_PATH)[: args.limit or None]:
        print(f"\n[{q['question_id']}] {q['type']} | {q['question']}")
        row = {c: "" for c in COLONNES}
        row.update({k: q[k] for k in ("question_id", "type", "question", "reponse_attendue", "source_attendue")})

        # ---------- 1. RAG ----------
        try:
            t0 = time.time()
            rag = appel_rag(q["question"])
            row["rag_time_seconds"] = round(time.time() - t0, 2)
            ids = sorted({s["document_id"] for s in rag["sources"] if s.get("document_id")})
            row.update({
                "rag_answer": rag["answer"],
                "rag_refused": rag["refused"],
                "rag_modele": rag.get("actual_model") or "",
                "rag_document_ids": ", ".join(ids),
                "rag_sources": ", ".join(s["source"] for s in rag["sources"]),
                # vérification objective : le document attendu est-il parmi les sources ? (vide pour le hors sujet)
                "rag_source_ok": (q["source_attendue"] in ids) if q["source_attendue"] else "",
            })
            print(f"  RAG : refusé={rag['refused']} | sources={row['rag_document_ids'] or '-'} | {row['rag_time_seconds']}s")
        except Exception as e:  # quota, réseau, FreeLLMAPI arrêté…
            row["rag_erreur"] = f"{type(e).__name__}: {e}"[:200]
            print(f"  RAG : ERREUR {row['rag_erreur']}")

        # ---------- 2. LLM seul ----------
        if not args.no_baseline:
            try:
                t0 = time.time()
                row["llm_alone_answer"] = appel_llm_seul(q["question"])
                row["llm_time_seconds"] = round(time.time() - t0, 2)
                print(f"  LLM seul : {row['llm_time_seconds']}s")
            except Exception as e:
                row["llm_erreur"] = f"{type(e).__name__}: {e}"[:200]
                print(f"  LLM seul : ERREUR {row['llm_erreur']}")

        rows.append(row)
        sauvegarder(rows)  # sauvegarde après chaque question : rien n'est perdu en cas d'arrêt

    print(f"\nRésultats enregistrés dans : {CSV_PATH} ({len(rows)} questions)")
    print("Étape suivante : annoter les colonnes verdict_* (correct / partiel / incorrect), puis : python scripts/evaluate.py --resume")


# =====================================================================================================
# ÉTAPE 3 : résumé à partir des verdicts manuels
# =====================================================================================================
def norm_verdict(v):
    v = unicodedata.normalize("NFKD", (v or "").strip().lower())
    return "".join(c for c in v if not unicodedata.combining(c))


def est_vrai(v):
    return str(v).strip().lower() == "true"


def mediane(rows, cle):
    vals = [float(r[cle]) for r in rows if r.get(cle) not in (None, "")]
    return f"{statistics.median(vals):.1f}" if vals else "—"


def resumer():
    if not CSV_PATH.exists():
        sys.exit(f"{CSV_PATH} introuvable : lancez d'abord l'évaluation (sans --resume).")
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    avert = []

    def stats(prefixe):
        v = [norm_verdict(r.get(f"verdict_{prefixe}")) for r in rows]
        invalides = [r["question_id"] for r, x in zip(rows, v) if x and x not in VERDICTS]
        vides = [r["question_id"] for r, x in zip(rows, v) if not x]
        if invalides:
            avert.append(f"verdict_{prefixe} invalide pour {', '.join(invalides)} (attendu : correct / partiel / incorrect)")
        if vides:
            avert.append(f"verdict_{prefixe} non rempli pour {', '.join(vides)}")
        return v

    vr, vl = stats("rag"), stats("llm")

    def cellule(v):
        notes = [x for x in v if x in VERDICTS]
        if not notes:
            return "—", "—"
        c, p, i = (notes.count(x) for x in VERDICTS)
        return f"{c}/{len(notes)}", f"{c} / {p} / {i}"

    (rc, rd), (lc, ld) = cellule(vr), cellule(vl)
    repondables = [r for r in rows if r["source_attendue"]]
    src_ok = sum(est_vrai(r["rag_source_ok"]) for r in repondables)
    refus_a_tort = sum(est_vrai(r["rag_refused"]) for r in repondables)
    hs = [(r, a, b) for r, a, b in zip(rows, vr, vl) if not r["source_attendue"]]
    modeles = sorted({r["rag_modele"] for r in rows if r.get("rag_modele")})

    lignes = [f"# Résultats de l'évaluation ({n} questions, notation manuelle)", "",
              "| Métrique | RAG | LLM seul |", "|---|---|---|",
              f"| Réponses correctes | {rc} | {lc} |",
              f"| Détail correct / partiel / incorrect | {rd} | {ld} |",
              f"| Document attendu dans les sources | {src_ok}/{len(repondables)} | aucune source |",
              f"| Refus à tort (questions répondables) | {refus_a_tort}/{len(repondables)} | — |",
              f"| Temps de réponse médian (s) | {mediane(rows, 'rag_time_seconds')} | {mediane(rows, 'llm_time_seconds')} |"]
    if hs:
        r, a, b = hs[0]
        lignes.append(f"| Question hors sujet ({r['question_id']}) | {a or '—'} | {b or '—'} |")

    lignes += ["", "## Par type de question (réponses « correct » / questions notées)", "",
               "| Type | n | RAG | LLM seul |", "|---|---|---|---|"]
    for t in sorted({r["type"] for r in rows}):
        idx = [k for k, r in enumerate(rows) if r["type"] == t]
        f = lambda v: f"{sum(v[k] == 'correct' for k in idx)}/{sum(v[k] in VERDICTS for k in idx)}"
        lignes.append(f"| {t} | {len(idx)} | {f(vr)} | {f(vl)} |")

    # accord entre évaluateurs A et B (si les deux ont noté)
    for p, label in (("rag", "RAG"), ("llm", "LLM seul")):
        paires = [(norm_verdict(r.get(f"verdict_{p}_A")), norm_verdict(r.get(f"verdict_{p}_B"))) for r in rows]
        paires = [(a, b) for a, b in paires if a in VERDICTS and b in VERDICTS]
        if paires:
            acc = sum(a == b for a, b in paires)
            lignes.append(f"\nAccord entre évaluateurs A et B ({label}) : {acc}/{len(paires)} questions identiques.")

    lignes.append(f"\nModèle(s) ayant répondu (RAG) : {', '.join(modeles) or '—'}")
    if len(modeles) > 1:
        lignes.append("\n> ⚠ Plusieurs modèles ont répondu (routage auto) : à signaler dans le rapport.")
    erreurs = [r["question_id"] for r in rows if r.get("rag_erreur") or r.get("llm_erreur")]
    if erreurs:
        lignes.append(f"\n> ⚠ Questions en erreur (à relancer ou à exclure) : {', '.join(erreurs)}")
    texte = "\n".join(lignes) + "\n"
    (OUT_DIR / "evaluation_summary.md").write_text(texte, encoding="utf-8")
    print(texte)
    for a in avert:
        print("⚠", a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--resume", action="store_true", help="calculer le tableau à partir des verdicts manuels")
    ap.add_argument("--no-baseline", action="store_true", help="ne pas interroger le LLM seul")
    ap.add_argument("--limit", type=int, default=0, help="n'évaluer que les N premières questions")
    ap.add_argument("--force", action="store_true", help="écraser un fichier de résultats existant")
    args = ap.parse_args()
    resumer() if args.resume else executer(args)


if __name__ == "__main__":
    main()