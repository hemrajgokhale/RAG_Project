
import asyncio

from app.answer_evaluator import evaluate_answer


async def main():

    question = "What is the return period?"

    context = """
    Customers can return eligible products
    within 30 days of delivery.
    """

    answer = (
        "Based on the policy, customers can return "
        "eligible products within 30 days of delivery."
    )

    result = await evaluate_answer(
        question,
        context,
        answer
    )

    print("Evaluation Results:")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
