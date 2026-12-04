
import json
import httpx

from app.config import GEMINI_API_KEY, GEMINI_MODEL


async def evaluate_answer(question, context, answer):

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY missing in .env")

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    prompt = f"""
You are an evaluator for a Retrieval Augmented Generation system.

Evaluate the generated answer using the question and retrieved context.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Evaluation rules:

1. Faithfulness:
Check whether the answer is supported by the retrieved context.

2. Answer Relevance:
Check whether the answer directly addresses the question.

Give each score between 0 and 1.

Return ONLY valid JSON in this exact format:
{{
    "faithfulness": 0.0,
    "answer_relevance": 0.0,
    "reason": "Short explanation"
}}
"""

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json"
        }
    }

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            url,
            headers=headers,
            json=payload
        )

        response.raise_for_status()

        result = response.json()

        candidates = result.get("candidates", [])

        if not candidates:
            raise ValueError("Gemini did not return an evaluation.")

        text = candidates[0]["content"]["parts"][0]["text"]

        evaluation = json.loads(text)

        return evaluation
