
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pypdf import PdfReader

from app.ingestion import ingest_text
from app.retrieval import retrieve_documents
from app.llm import generate_answer, rewrite_question
from app.reranking import rerank_documents
from app.memory import (
    create_conversation,
    get_history,
    get_conversation,
    add_message,
    clear_history,
    get_all_conversations
)
from uuid import uuid4


app = FastAPI(title="RAG E-commerce Assistant")


class AskRequest(BaseModel):
    question: str
    conversation_id: str | None = None


@app.get("/health")
async def health():
    return {
        "status": "success",
        "message": "RAG API is running"
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in [".txt", ".pdf"]:
        raise HTTPException(
            status_code=400,
            detail="Only TXT and PDF files are supported"
        )

    content = await file.read()

    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 5 MB"
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    try:
        if extension == ".txt":
            text = content.decode("utf-8-sig")

        else:
            import io

            reader = PdfReader(io.BytesIO(content))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        if not text.strip():
            raise ValueError("No readable text found")

        source = f"{uuid4().hex}_{filename}"

        total_chunks = ingest_text(text, source)

        return {
            "status": "success",
            "filename": filename,
            "total_chunks": total_chunks
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )




@app.post("/ask")
async def ask_question(request: AskRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        # Create or reuse conversation ID
        conversation_id = (
            request.conversation_id or str(uuid4())
        )

        create_conversation(conversation_id)

        # Get previous conversation
        history = get_history(conversation_id)

       # Rewrite follow-up into a standalone search query
        search_query = await rewrite_question(
            question,
            history
        )

        # Retrieve documents using rewritten query
        results = retrieve_documents(
            search_query,
            top_k=5
        )

        # Rerank using the rewritten query
        results = rerank_documents(
            search_query,
            results,
            top_k=3
        )

        print("Conversation ID:", conversation_id)
        print("Conversation History:", history)
        print("Original Question:", question)
        print("Rewritten Search Query:", search_query)

        if not results:
            answer = "Information not found in knowledge base."

            add_message(conversation_id, "user", question)
            add_message(conversation_id, "assistant", answer)

            return {
                "conversation_id": conversation_id,
                "question": question,
                "answer": answer,
                "sources": []
            }

        # Prepare context
        context = "\n".join(
            item["document"] for item in results
        )

        print("\n========== RETRIEVED CONTEXT ==========")
        print(context)
        print("=======================================\n")

        print("Question sent to LLM:", question)
        print("History sent to LLM:", history)

        # Generate answer with conversation history
        answer = await generate_answer(
            question,
            context,
            history
        )

        # Save conversation
        add_message(conversation_id, "user", question)
        add_message(conversation_id, "assistant", answer)

        # Prepare sources
        sources = [
            {
                "source": item["source"],
                "chunk_number": item["chunk_number"],
                "distance": round(item["distance"], 4),
                "similarity": round(1 - item["distance"], 4),
                "rerank_score": round(item["rerank_score"], 4)
            }
            for item in results
        ]

        return {
            "conversation_id": conversation_id,
            "question": question,
            "answer": answer,
            "retrieved_documents": len(results),
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )



@app.get("/conversations/{conversation_id}")
async def get_conversation_api(conversation_id: str):

    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return conversation


@app.get("/conversations")
async def list_conversations():

    conversations = get_all_conversations()

    return {
        "total_conversations": len(conversations),
        "conversations": conversations
    }


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):

    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    clear_history(conversation_id)

    return {
        "message": "Conversation deleted successfully",
        "conversation_id": conversation_id
    }


