"""Split manuals and SOPs (.md or .txt) into chunks, one section at a time."""
import hashlib
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)


def chunk_file(path: Path) -> list[dict]:
    chunks = []
    for section in re.split(r"(?m)^(?=## )", path.read_text(encoding="utf-8")):
        if not section.startswith("## "):
            continue
        title, _, body = section[3:].partition("\n")
        for n, text in enumerate(SPLITTER.split_text(body.strip())):
            key = hashlib.sha1(f"{path.name}|{title}|{n}".encode()).hexdigest()
            chunks.append({"id": key, "source": path.name, "section": title.strip(), "content": text})
    return chunks


def chunk_folder(folder: Path) -> list[dict]:
    return [c for p in sorted(folder.glob("*")) if p.suffix in (".md", ".txt") for c in chunk_file(p)]
