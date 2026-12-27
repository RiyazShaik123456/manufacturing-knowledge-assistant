"""Azure AI Search (keyword + vector) when configured; otherwise simple word matching."""
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from app.ingest import chunk_folder

load_dotenv()
DOCS = Path(__file__).parent.parent / "docs"
DIMENSIONS = 1536  # text-embedding-3-small; change if you use another model
STOPWORDS = set("a an and are be can do does for how i if in is it of on should the to what when with".split())


def azure_configured() -> bool:
    return all(os.getenv(k) for k in (
        "AZURE_SEARCH_ENDPOINT", "AZURE_SEARCH_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_OPENAI_EMBED_DEPLOYMENT"))


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9-]+", text.lower())) - STOPWORDS


class LocalSearch:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, question: str, k: int = 3) -> list[dict]:
        query = words(question)
        scored = [(len(query & words(f"{c['section']} {c['content']}")), c) for c in self.chunks]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [c for score, c in scored[:k] if score >= 2]  # require two shared words


def index_definition(name: str):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration, SearchableField, SearchField, SearchFieldDataType,
        SearchIndex, SimpleField, VectorSearch, VectorSearchProfile)
    text = SearchFieldDataType.String
    return SearchIndex(
        name=name,
        fields=[
            SimpleField(name="id", type=text, key=True),
            SimpleField(name="source", type=text, filterable=True),
            SearchableField(name="section", type=text),
            SearchableField(name="content", type=text),
            SearchField(name="vector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                        searchable=True, vector_search_dimensions=DIMENSIONS,
                        vector_search_profile_name="default"),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[VectorSearchProfile(name="default", algorithm_configuration_name="hnsw")]),
    )


def embedder():
    from langchain_openai import AzureOpenAIEmbeddings
    return AzureOpenAIEmbeddings(azure_deployment=os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"],
                                 api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))


class AzureSearch:
    def __init__(self):
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        self.name = os.getenv("AZURE_SEARCH_INDEX", "manuals")
        self.endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
        self.credential = AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"])
        self.client = SearchClient(self.endpoint, self.name, self.credential)
        self.embeddings = embedder()

    def upload(self, chunks):
        from azure.search.documents.indexes import SearchIndexClient
        SearchIndexClient(self.endpoint, self.credential).create_or_update_index(index_definition(self.name))
        vectors = self.embeddings.embed_documents([c["content"] for c in chunks])
        self.client.upload_documents([{**c, "vector": v} for c, v in zip(chunks, vectors)])

    def search(self, question: str, k: int = 3) -> list[dict]:
        from azure.search.documents.models import VectorizedQuery
        query = VectorizedQuery(vector=self.embeddings.embed_query(question),
                                k_nearest_neighbors=k, fields="vector")
        return list(self.client.search(search_text=question, vector_queries=[query],
                                       select=["source", "section", "content"], top=k))


def build_search():
    return AzureSearch() if azure_configured() else LocalSearch(chunk_folder(DOCS))
