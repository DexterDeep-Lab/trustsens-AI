import sys
from rag import retrieve

questions = sys.argv[1:] or [
    "What does ANSWER WITH CAUTION mean?",
    "Why is a loan flagged as out-of-distribution?",
    "What is the capital of France?",
    "Who won the cricket world cup?",
]
for q in questions:
    print("\nQ:", q)
    for h in retrieve(q, k=5):
        print(f"  {h['score']:.2f}  {h['source']} #{h['chunk']}  {h['text'][:70]!r}")