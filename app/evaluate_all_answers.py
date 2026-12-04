
import asyncio
import time

from app.evaluation_dataset import evaluation_dataset
from app.retrieval import retrieve_documents
from app.llm import generate_answer
from app.answer_evaluator import evaluate_answer


async def evaluate_all_answers():

    total_faithfulness = 0
    total_relevance = 0

    total_retrieval_time = 0
    total_generation_time = 0
    total_evaluation_time = 0
    total_pipeline_time = 0

    for index, item in enumerate(evaluation_dataset, start=1):

        question = item["question"]

         # Start total pipeline timer
        pipeline_start = time.perf_counter()

        # Step 1: Retrieval
        retrieval_start = time.perf_counter()

        documents = retrieve_documents(question, top_k=3)

        retrieval_time = time.perf_counter() - retrieval_start

        # Step 2: Prepare context
        context = "\n\n".join(
            doc["document"] for doc in documents
        )

        # Step 3: Generate answer
        generation_start = time.perf_counter()

        answer = await generate_answer(
            question,
            context
        )

        generation_time = time.perf_counter() - generation_start

        # Step 4: Evaluate answer
        evaluation_start = time.perf_counter()

        evaluation = await evaluate_answer(
            question,
            context,
            answer
        )

        evaluation_time = time.perf_counter() - evaluation_start

        # Total pipeline time
        pipeline_time = time.perf_counter() - pipeline_start

        # Accumulate performance metrics
        total_retrieval_time += retrieval_time
        total_generation_time += generation_time
        total_evaluation_time += evaluation_time
        total_pipeline_time += pipeline_time

        # Evaluation scores
        faithfulness = float(evaluation["faithfulness"])
        relevance = float(evaluation["answer_relevance"])

        total_faithfulness += faithfulness
        total_relevance += relevance

        # Print question results
        print(f"\nQuestion {index}: {question}")
        print("Answer:", answer)
        print("Faithfulness:", faithfulness)
        print("Answer Relevance:", relevance)
        print("Reason:", evaluation["reason"])

        # Print performance metrics
        print("Retrieval Time:", round(retrieval_time, 3), "sec")
        print("Generation Time:", round(generation_time, 3), "sec")
        print("Evaluation Time:", round(evaluation_time, 3), "sec")
        print("Total Pipeline Time:", round(pipeline_time, 3), "sec")

    count = len(evaluation_dataset)

    # Final evaluation results
    print("\n========== FINAL RESULTS ==========")

    print(
        "Average Faithfulness:",
        round(total_faithfulness / count, 2)
    )

    print(
        "Average Answer Relevance:",
        round(total_relevance / count, 2)
    )

    # Final performance summary
    print("\n========== PERFORMANCE SUMMARY ==========")

    print(
        "Average Retrieval Time:",
        round(total_retrieval_time / count, 3),
        "sec"
    )

    print(
        "Average Generation Time:",
        round(total_generation_time / count, 3),
        "sec"
    )

    print(
        "Average Evaluation Time:",
        round(total_evaluation_time / count, 3),
        "sec"
    )

    print(
        "Average Total Pipeline Time:",
        round(total_pipeline_time / count, 3),
        "sec"
    )


if __name__ == "__main__":
    asyncio.run(evaluate_all_answers())
