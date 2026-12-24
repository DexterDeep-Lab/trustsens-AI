import os
import sys
import json
from pathlib import Path
import faiss
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer
import re
import time

STOP = {"what", "does", "do", "is", "are", "the", "a", "an", "of", "to", "in", "on",
        "for", "and", "or", "how", "why", "when", "with", "mean", "means", "it",
        "this", "that", "be", "can", "should", "i", "my", "me", "you", "your"}


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

embed = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(str(ROOT / "models" / "kb.index"))
chunks = json.loads((ROOT / "models" / "kb_chunks.json").read_text(encoding="utf-8"))
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.environ["GEMINI_MODEL"]

MIN_SCORE = 0.20
REFUSAL = "I could not find this in the documents."


def retrieve(question, k=4):
    v = embed.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(v, len(chunks))
    q = words(question)
    hits = []
    for s, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        c = chunks[i]
        overlap = len(q & words(c["text"])) / len(q) if q else 0.0
        hits.append({**c, "score": float(s) + 0.4 * overlap})
    hits.sort(key=lambda h: -h["score"])
    return hits[:k]


def build_prompt(question, hits):
    context = "\n\n".join(f"[{n + 1}] ({h['source']}) {h['text']}" for n, h in enumerate(hits))
    return (
        "You are a careful assistant for a loan-risk system. Answer the question using ONLY "
        "the numbered sources below. Cite sources like [1]. If the sources do not contain "
        f"the answer, say '{REFUSAL}' Keep it under 120 words.\n\n"
        f"SOURCES:\n{context}\n\nQUESTION: {question}"
    )


def answer(question, k=4):
    hits = retrieve(question, k)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return REFUSAL, hits
    last = ""
    for wait in (0, 5, 15):
        time.sleep(wait)
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=build_prompt(question, hits))
            return resp.text, hits
        except Exception as e:
            last = str(e)
            if "503" not in last and "UNAVAILABLE" not in last:
                break
    return f"[Gemini error] {last[:300]}", hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What happens when a loan is sent to human review?"
    text, hits = answer(q)
    print(text, "\n\nSources used:")
    for n, h in enumerate(hits):
        print(f"[{n + 1}] {h['source']} (match {h['score']:.2f})")