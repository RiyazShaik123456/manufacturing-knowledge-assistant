"""Does the right section come back first? A tiny check on made-up questions."""
from app.search import build_search

CASES = [
    ("The pump has abnormal vibration, what should I check?", "Abnormal vibration"),
    ("There is a leak at the pump seal", "Seal leak"),
    ("How do I clear a belt jam?", "Belt jam"),
]
search = build_search()
correct = sum(bool(h := search.search(q)) and h[0]["section"] == want for q, want in CASES)
print(f"Top-1 retrieval: {correct}/{len(CASES)}")
