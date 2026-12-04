
import httpx
import asyncio
from app.config import GEMINI_API_KEY, GEMINI_MODEL



async def generate_answer(question, context, history=None):

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY missing in .env")

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    history_text = ""

    if history:
        history_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in history
        )

    # IMPORTANT: Prompt must be outside if history
    prompt = f"""
You are a helpful policy assistant.

Your task is to answer the current question using
the retrieved knowledge base context.

Instructions:
1. Use conversation history to understand follow-up questions.
2. Use retrieved context as the source of policy information.
3. Answer clearly and accurately.
4. Do not invent facts or policy conditions.
5. If information is unavailable in the context, respond:
   Information not found in the knowledge base.

Conversation History:
{history_text}

Retrieved Context:
{context}

Current User Question:
{question}

Answer:
"""

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 512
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
            raise ValueError("Gemini did not return a response.")

        parts = candidates[0]["content"]["parts"]

        answer = "".join(
            part.get("text", "") for part in parts
        )

        return answer.strip()



async def rewrite_question(question, history=None):

    if not history:
        return question

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    prompt = f"""
You are a query rewriting assistant for a RAG system.

Your task is to convert the user's follow-up question
into a standalone search query using conversation history.

Rules:
- Resolve pronouns such as it, they, this, and that.
- Preserve the original meaning.
- Do not answer the question.
- Return only the rewritten question.
- If the question is already clear, return it unchanged.

Conversation History:
{history_text}

Current Question:
{question}

Standalone Search Query:
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 100
        }
    }
    

    async with httpx.AsyncClient(timeout=60) as client:

        for attempt in range(3):
            try:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload
                )

                response.raise_for_status()
                break

            except httpx.HTTPStatusError as error:

                if error.response.status_code not in [429, 500, 502, 503, 504]:
                    raise

                if attempt == 2:
                    raise

                wait_time = 2 ** (attempt + 1)

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                await asyncio.sleep(wait_time)
