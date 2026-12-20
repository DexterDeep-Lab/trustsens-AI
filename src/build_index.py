from pathlib import Path
import json
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "knowledge_base"
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)


def read(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk(text, size=800, overlap=150):
    text = " ".join(text.split())
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out

def split_md(text):
    parts, cur = [], []
    for line in text.splitlines():
        if line.startswith("## ") and cur:
            parts.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        parts.append("\n".join(cur))
    return [p.strip() for p in parts if len(p.strip()) > 60]

chunks = []
for f in sorted(KB.iterdir()):
    if f.suffix.lower() in {".pdf", ".txt", ".md"} and f.name != "sources.md":
        if f.suffix.lower() == ".md":
            parts = split_md(read(f))
        else:
            parts = [c for c in chunk(read(f)) if len(c) > 100]
        for j, c in enumerate(parts):
            chunks.append({"source": f.name, "chunk": j, "text": c})
        print(f"{f.name}: {len(parts)} chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                   show_progress_bar=True).astype("float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

faiss.write_index(index, str(OUT / "kb.index"))
(OUT / "kb_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
print("Indexed", len(chunks), "chunks")