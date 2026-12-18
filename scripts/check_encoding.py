"""Affiche l'encodage détecté pour chaque .md du corpus."""
from pathlib import Path
import sys

# Met la racine du projet (deepseek/) dans sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config

def detect(path: Path) -> str:
    raw = path.read_bytes()[:4]
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return "UTF-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return "UTF-8 with BOM"
    try:
        path.read_bytes().decode("utf-8")
        return "UTF-8"
    except UnicodeDecodeError:
        return "cp1252/latin-1 (ou autre)"

for p in sorted(Path(Config.CORPUS_DIR).glob("*.md")):
    print(f"{p.name:45s} → {detect(p)}")