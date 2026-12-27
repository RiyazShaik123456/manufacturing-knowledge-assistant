# Manufacturing Knowledge Assistant (RAG demo)

A personal demo with made-up manuals. It contains no employer code or data. Do not use its answers for real equipment.

## Flow
Manuals/SOPs -> split by section -> Azure OpenAI embeddings -> Azure AI Search
Question -> keyword + vector search -> answer with citations, or refuse

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optional: add Azure values
python ingest_to_azure.py        # only with Azure values
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs and try `POST /ask`. A support portal can call the same endpoint.

## Test
```bash
pytest
python evaluate.py
```

## Limits
- Offline mode matches words and shows one passage, so it can pick a wrong one.
- The three evaluation questions are a smoke test, not a quality measure.
- A citation shows the passage used, not that the answer is correct.
- Removing a file from docs/ does not remove it from an existing Azure index.
- No real support portal is connected.
