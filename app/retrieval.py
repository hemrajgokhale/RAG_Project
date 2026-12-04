
import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "chroma_db"

# Embedding model
embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# ChromaDB connection
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Get existing collection
collection = client.get_collection(
    name="ecommerce_knowledge",
    embedding_function=embedding_function
)



def retrieve_documents(question, top_k=3):
    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    retrieved_data = []

    for document, distance, metadata in zip(
        documents, distances, metadatas
    ):
        retrieved_data.append({
            "document": document,
            "distance": distance,
            "source": metadata.get("source", "unknown"),
            "chunk_number": metadata.get("chunk_number")
        })

    return retrieved_data




if __name__ == "__main__":

    question = "Can I cancel my order before shipping?"

    results = retrieve_documents(question, top_k=3)

    for item in results:
        print("\nDocument:", item["document"])
        print("Distance:", item["distance"])
