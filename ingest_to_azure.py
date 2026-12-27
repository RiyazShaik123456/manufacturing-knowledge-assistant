"""Create the Azure AI Search index and upload the files in docs/."""
from app.ingest import chunk_folder
from app.search import DOCS, AzureSearch, azure_configured

if not azure_configured():
    raise SystemExit("Fill in the Azure values in .env first.")
chunks = chunk_folder(DOCS)
AzureSearch().upload(chunks)
print(f"Uploaded {len(chunks)} chunks")
