import re
import sys
import time
import numpy as np
from google.genai import types
from rag import embed, client, MODEL, retrieve, build_prompt, REFUSAL, MIN_SCORE

N = 3


def check(question, n=N):
    hits = retrieve(question)
    top = hits[0]["score"] if hits else 0.0
    if top < MIN_SCORE:
        return {"label": "LOW", "why": "no relevant source found", "top_score": top,
                "consistency": None, "cited": 0.0, "answer": REFUSAL}

    prompt = build_prompt(question, hits)
  
    answers = []
    try:
        for _ in range(n):
            r = client.models.generate_content(
                model=MODEL, contents=prompt,
                config=types.GenerateContentConfig(temperature=0.9))
            answers.append(r.text.strip())
            time.sleep(1)
    except Exception as e:
        return {"label": "UNAVAILABLE", "why": f"LLM call failed: {str(e)[:80]}",
                "top_score": top, "consistency": None, "cited": 0.0,
                "answer": "(Gemini unavailable)"}

    E = embed.encode(answers, normalize_embeddings=True)
    sims = E @ E.T
    consistency = float(sims[np.triu_indices(n, 1)].mean())
    cited = float(np.mean([bool(re.search(r"\[\d+\]", a)) for a in answers]))
    refused = sum(REFUSAL in a for a in answers)

    if refused or consistency < 0.70 or cited < 0.6:
        label, why = "LOW", "answers disagree, lack citations or refuse"
    elif consistency >= 0.85 and cited == 1.0 and top >= 0.30:
        label, why = "HIGH", "answers agree, cite sources and match the documents well"
    else:
        label, why = "MEDIUM", "partly consistent or weaker source match"
    return {"label": label, "why": why, "top_score": top,
            "consistency": consistency, "cited": cited, "answer": answers[0]}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What does SEND TO HUMAN REVIEW mean?"
    r = check(q)
    print(r["answer"], "\n")
    print(f"Reliability: {r['label']} ({r['why']})")
    print(f"Top source match: {r['top_score']:.2f} | consistency: {r['consistency']} | answers with citations: {r['cited']:.0%}")