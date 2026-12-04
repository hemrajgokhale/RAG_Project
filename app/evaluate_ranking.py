
from app.evaluation_dataset import evaluation_dataset
from app.retrieval import retrieve_documents
from app.reranking import rerank_documents


def calculate_reciprocal_rank(results, relevant_text):
    relevant_text = relevant_text.lower()

    for rank, item in enumerate(results, start=1):
        if relevant_text in item["document"].lower():
            return 1 / rank

    return 0


def evaluate_ranking():
    total_before = 0
    total_after = 0

    for item in evaluation_dataset:
        question = item["question"]
        relevant_text = item["relevant_text"]

        # Retrieve top 5 documents
        retrieved = retrieve_documents(question, top_k=5)

        # Calculate MRR before reranking
        before_mrr = calculate_reciprocal_rank(
            retrieved, relevant_text
        )

        # Rerank and keep top 3
        reranked = rerank_documents(
            question, retrieved, top_k=3
        )

        # Calculate MRR after reranking
        after_mrr = calculate_reciprocal_rank(
            reranked, relevant_text
        )

        total_before += before_mrr
        total_after += after_mrr

        print("\nQuestion:", question)
        print("MRR Before Reranking:", round(before_mrr, 2))
        print("MRR After Reranking:", round(after_mrr, 2))

    count = len(evaluation_dataset)

    print("\n========== FINAL RESULTS ==========")
    print("Average MRR Before:", round(total_before / count, 2))
    print("Average MRR After:", round(total_after / count, 2))


if __name__ == "__main__":
    evaluate_ranking()
