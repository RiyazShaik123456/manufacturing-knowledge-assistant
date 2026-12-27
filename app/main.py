import secrets
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.answer import answer, chat_model
from app.search import azure_configured, build_search

app = FastAPI(title="Manufacturing Knowledge Assistant (demo)")
search = build_search()
llm = chat_model() if azure_configured() else None


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def check_key(x_api_key: str | None = Header(default=None)):
    """A support portal sends the X-API-Key header. No key set means open, for local use."""
    expected = os.getenv("APP_API_KEY")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(401, "Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok", "mode": "azure" if llm else "offline"}


@app.post("/ask", dependencies=[Depends(check_key)])
def ask(body: Question):
    return answer(body.question, search, llm)


from fastapi.responses import RedirectResponse


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")
