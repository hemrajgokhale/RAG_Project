from pathlib import Path
import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_PATH = BASE_DIR / "documents" / "refund_policy.txt"
DB_PATH = BASE_DIR / "chroma_db"

# Embedding model
embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# ChromaDB client
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Create collection
collection = client.get_or_create_collection(
    name="ecommerce_knowledge",
    embedding_function=embedding_function
)


def load_document():
    text = DOCUMENT_PATH.read_text(encoding="utf-8")
    return text


def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def store_documents():
    text = load_document()

    chunks = chunk_text(text)

    ids = [
        f"refund_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": "refund_policy.txt",
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

    print(f"Total chunks stored: {len(chunks)}")


def ingest_text(text, source):
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text found in document")

    ids = [
        f"{source}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": source,
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

    return len(chunks)


if __name__ == "__main__":
    store_documents()