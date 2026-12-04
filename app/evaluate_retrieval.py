
from app.evaluation_dataset import evaluation_dataset
from app.retrieval import retrieve_documents


def evaluate_retrieval(top_k=3):
    total_precision = 0
    total_recall = 0

    for item in evaluation_dataset:
        question = item["question"]
        relevant_text = item["relevant_text"].lower()

        results = retrieve_documents(question, top_k=top_k)

        relevant_retrieved = 0

        for result in results:
            document = result["document"].lower()

            if relevant_text in document:
                relevant_retrieved += 1

        precision = (
            relevant_retrieved / len(results) if results else 0
        )

        # Each dataset question has one expected relevant text.
        recall = 1 if relevant_retrieved > 0 else 0

        total_precision += precision
        total_recall += recall

        print("\nQuestion:", question)
        print("Precision@K:", round(precision, 2))
        print("Recall@K:", round(recall, 2))

    count = len(evaluation_dataset)

    print("\n========== FINAL RESULTS ==========")
    print("Average Precision@K:", round(total_precision / count, 2))
    print("Average Recall@K:", round(total_recall / count, 2))


if __name__ == "__main__":
    evaluate_retrieval(top_k=3)
