"""Chargement du corpus et découpage en passages."""
import csv
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Config


def _pick(row: dict, *keys, default=""):
    for k in keys:
        if k in row and row[k]:
            return row[k]
    return default


def _read_text_smart(path: Path) -> str:
    """Lit un fichier texte en détectant BOM / encodage (UTF-8, UTF-16, cp1252…)."""
    raw = path.read_bytes()

    # BOMs explicites
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")

    # UTF-8 pur
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass

    # Fallbacks courants sur Windows
    for enc in ("cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue

    # Dernier recours : on ne crashe pas
    return raw.decode("utf-8", errors="replace")


def load_metadata(path: str) -> dict:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {}
    for row in rows:
        fname = _pick(row, "fichier", "nom_fichier", "filename", "file")
        if fname:
            index[Path(fname.strip()).name] = row
    return index


def load_documents() -> list[Document]:
    meta = load_metadata(Config.METADATA_PATH)
    corpus = Path(Config.CORPUS_DIR)
    if not corpus.exists():
        raise FileNotFoundError(f"Corpus introuvable : {corpus}")

    docs: list[Document] = []
    for path in sorted(corpus.glob("*.md")):
        content = _read_text_smart(path)
        m = meta.get(path.name, {})
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                    "document_id": _pick(m, "document_id", "identifiant", "id", "doc_id"),
                    "titre": _pick(m, "titre", "title") or path.stem,
                    "type": _pick(m, "type", "type_document"),
                    "date_publication": _pick(m, "date_publication", "date"),
                    "version": _pick(m, "version"),
                    "url": _pick(m, "source_url", "url"),
                },
            )
        )
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        separators=["\n### ", "\n## ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for doc in docs:
        parts = re.split(r"\n(?=##\s)", doc.page_content)
        current_section = ""
        for part in parts:
            m = re.match(r"##\s+(.+)", part)
            if m:
                current_section = m.group(1).strip()
            for sub in splitter.split_text(part):
                if not sub.strip():
                    continue
                md = dict(doc.metadata)
                md["section"] = current_section
                chunks.append(Document(page_content=sub.strip(), metadata=md))
    for idx, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}::{idx}"
    return chunks