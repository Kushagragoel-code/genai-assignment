#!/usr/bin/env python3
"""
FastAPI Server exposing RAG + Conversation Memory Chatbot API.

Features:
- Wraps existing LangChain LCEL RAG chain and Chroma DB from 'ask.py'.
- Conversation memory per session_id using RunnableWithMessageHistory.
- CORS middleware enabled for all origins, methods, and headers.
- Exposes '/ask' endpoint returning JSON answers.
"""

import os
import sys
import warnings

# Ensure unbuffered standard output for clean logs
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")
try:
    from langchain_core._api.deprecation import LangChainDeprecationWarning
    warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
except ImportError:
    pass

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

# Import existing RAG + memory chain logic from ask.py without rewriting
from ask import create_rag_with_memory_chain

# Load environment variables
load_dotenv()

# Initialize FastAPI application
app = FastAPI(
    title="Gemini RAG Chatbot API & Web UI",
    description="FastAPI service with Gemini/ChatGPT UI wrapping LangChain LCEL RAG chain and Chroma DB.",
    version="1.0.0"
)

# Enable CORS for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # Allow requests from any origin/domain
    allow_credentials=True,
    allow_methods=["*"],            # Allow all HTTP methods (GET, POST, OPTIONS, etc.)
    allow_headers=["*"],            # Allow all headers
)

# Mount static assets directory
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Initialize the existing RAG chain with memory wrapper
# Loads existing Chroma vector database from the 'db' folder with top-3 retriever
print("Initializing RAG + Memory chain from existing vector store 'db'...")
try:
    chain_with_history, retriever, vector_store, session_store = create_rag_with_memory_chain(
        db_dir="db",
        k=3
    )
    print("RAG + Memory chain successfully initialized and ready!")
except Exception as init_err:
    print(f"Error initializing RAG chain: {init_err}")
    chain_with_history = None


class AskRequest(BaseModel):
    """Schema for POST /ask request body."""
    question: str = Field(..., description="The user's question to query the chatbot.")
    session_id: str = Field(default="default", description="Unique conversation session ID for memory tracking.")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is a binary search tree?",
                "session_id": "session_1"
            }
        }


class AskResponse(BaseModel):
    """Schema for /ask response."""
    question: str
    answer: str
    session_id: str


@app.get("/")
def serve_ui():
    """Serve the Gemini / ChatGPT-inspired chat UI."""
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "status": "online",
        "service": "RAG Chatbot API",
        "endpoints": {
            "ask_post": "POST /ask (JSON body: {'question': '...', 'session_id': '...'})",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "chain_ready": chain_with_history is not None}


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(payload: AskRequest):
    """
    POST /ask: Process user question through existing RAG + memory chain and return JSON response.
    """
    if chain_with_history is None:
        raise HTTPException(
            status_code=500,
            detail="RAG chain is not initialized. Please ensure the 'db' folder exists and GEMINI_API_KEY is configured."
        )

    clean_question = payload.question.strip() if payload.question else ""
    if not clean_question:
        raise HTTPException(status_code=400, detail="The 'question' field cannot be empty.")

    session_id = payload.session_id.strip() or "default"

    try:
        # Run through existing RAG chain with session memory
        config = {"configurable": {"session_id": session_id}}
        answer = chain_with_history.invoke({"question": clean_question}, config=config)

        return AskResponse(
            question=clean_question,
            answer=str(answer),
            session_id=session_id
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(err)}")


@app.get("/ask", response_model=AskResponse)
async def ask_get_endpoint(
    question: str = Query(..., description="The user's question"),
    session_id: str = Query(default="default", description="Conversation session ID")
):
    """
    GET /ask: Convenience endpoint for simple browser/query testing.
    """
    return await ask_endpoint(AskRequest(question=question, session_id=session_id))


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"Starting server on http://localhost:{port}")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
