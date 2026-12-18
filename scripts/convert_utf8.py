"""Convertit tous les .md de data/documents/ en UTF-8 (sans BOM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import Config

corpus = Path(Config.CORPUS_DIR)
converted = 0
for path in sorted(corpus.glob("*.md")):
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")

    path.write_bytes(text.encode("utf-8"))
    converted += 1
    print(f"✅ {path.name:45s} → UTF-8 ({len(text)} chars)")

print(f"\n{converted} fichiers convertis.")