
from sentence_transformers import CrossEncoder

# Load reranking model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(question, documents, top_k=3):

    if not documents:
        return []

    # Create query-document pairs
    pairs = [
        (question, item["document"])
        for item in documents
    ]

    # Generate relevance scores
    scores = reranker.predict(pairs)

    # Attach scores to documents
    for item, score in zip(documents, scores):
        item["rerank_score"] = float(score)

    # Sort by highest relevance score
    reranked_documents = sorted(
        documents,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_documents[:top_k]
