
import asyncio

from app.retrieval import retrieve_documents
from app.llm import generate_answer


async def main():

    question = "How many days does a refund take?"

    # Step 1: Retrieve relevant documents
    results = retrieve_documents(question, top_k=3)

    # Step 2: Prepare context
    context = "\n".join(
        item["document"] for item in results
    )

    # Step 3: Generate answer using LLM
    answer = await generate_answer(question, context)

    print("\nUser Question:", question)
    print("\nAI Answer:", answer)


if __name__ == "__main__":
    asyncio.run(main())
