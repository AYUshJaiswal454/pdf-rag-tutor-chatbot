"""
FastAPI server for the PDF Tutor Chatbot.
Wraps PDFTutor from tutor_bot.py — chain logic is NOT changed, only exposed as an API.

Run:
    export GOOGLE_API_KEY="your-key"
    export PDF_PATH="notes.pdf"          # Windows: set PDF_PATH=notes.pdf
    uvicorn server:app --reload --port 8000

Test:
    curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
         -d '{"question": "What is a tautology?"}'
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from tutor_bot import PDFTutor, TutorAnswer

PDF_PATH = os.getenv("PDF_PATH", "notes.pdf")
tutor = None


# Build the vector store ONCE when the server starts (not on every request)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global tutor
    if not os.path.exists(PDF_PATH):
        raise RuntimeError(f"PDF not found: {PDF_PATH}. Set the PDF_PATH environment variable.")
    tutor = PDFTutor(PDF_PATH)
    print("Tutor is ready at http://localhost:8000")
    yield


app = FastAPI(title="PDF Tutor Chatbot", lifespan=lifespan)

# CORS: lets index.html (opened from file:// or any localhost port) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Question(BaseModel):
    question: str


@app.get("/")
def health():
    return {"status": "ok", "pdf": PDF_PATH}


@app.post("/ask", response_model=TutorAnswer)
def ask(body: Question):
    q = body.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        return tutor.ask(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tutor error: {e}")
