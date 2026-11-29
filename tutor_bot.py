"""
PDF Tutor Chatbot (RAG) — answers ONLY from your PDF, replies in JSON,
and rejects questions that are out of context.

Stack: LangChain + Google Gemini (LLM + embeddings) + FAISS vector store.

Run:
    export GOOGLE_API_KEY="your-key"      # Windows: set GOOGLE_API_KEY=your-key
    python tutor_bot.py notes.pdf
"""

import os
import sys
import json
import time
from typing import List

from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# ---------------- CONFIG ----------------
CHAT_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = 1200         # characters per chunk
CHUNK_OVERLAP = 150       # overlap so sentences aren't cut in half
TOP_K = 4                 # how many chunks to retrieve
RELEVANCE_THRESHOLD = 0.55  # below this score, chunk is treated as "not relevant"
BATCH_SIZE = 90           # chunks per batch (free tier: 100 embed requests/minute)
INDEX_DIR = "faiss_index" # saved vector index (delete this folder if you change the PDF)
REJECT_MESSAGE = "Sorry, this question is outside the scope of the provided study material."


# ---------------- 1. JSON OUTPUT SCHEMA ----------------
# The LLM is forced to reply in exactly this shape.
class TutorAnswer(BaseModel):
    question: str = Field(description="The student's question, repeated as-is")
    in_context: bool = Field(description="True only if the context contains the answer")
    answer: str = Field(description="Tutor-style answer from the context, or the rejection message")
    key_points: List[str] = Field(description="2-4 short bullet points; empty list if rejected")
    source_pages: List[int] = Field(description="PDF page numbers used; empty list if rejected")
    confidence: str = Field(description="high, medium or low")


# ---------------- 2. LOAD + SPLIT + EMBED THE PDF ----------------
def build_vector_store(pdf_path: str) -> FAISS:
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    # If we already embedded this PDF before, just load it from disk (no API calls)
    if os.path.isdir(INDEX_DIR):
        print("Loading saved vector index ...")
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    print(f"Loading {pdf_path} ...")
    pages = PyMuPDFLoader(pdf_path).load()                 # one Document per page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    print(f"{len(pages)} pages -> {len(chunks)} chunks. Creating embeddings ...")

    # Free tier allows ~100 embedding requests per minute, so embed in batches and wait between them
    store = None
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        if store is None:
            store = FAISS.from_documents(batch, embeddings)
        else:
            store.add_documents(batch)
        done = min(i + BATCH_SIZE, len(chunks))
        print(f"  embedded {done}/{len(chunks)} chunks")
        if done < len(chunks):
            print("  waiting 60s for the free-tier rate limit ...")
            time.sleep(60)

    store.save_local(INDEX_DIR)                              # save so next run is instant
    print(f"Saved vector index to '{INDEX_DIR}/'")
    return store


# ---------------- 3. PROMPT ----------------
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a friendly tutor. Answer the student's question using ONLY the context below.\n"
     "Rules:\n"
     "1. If the context does not contain the answer, set in_context=false, "
     f"answer=\"{REJECT_MESSAGE}\", key_points=[], source_pages=[], confidence=\"high\".\n"
     "2. Never use outside knowledge, even if you know the answer.\n"
     "3. If answering, explain simply like a teacher and list the page numbers you used.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


# ---------------- 4. THE TUTOR ----------------
class PDFTutor:
    def __init__(self, pdf_path: str):
        self.store = build_vector_store(pdf_path)
        llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
        # with_structured_output => LLM output is parsed into TutorAnswer (valid JSON guaranteed)
        self.chain = PROMPT | llm.with_structured_output(TutorAnswer)

    def rejection(self, question: str) -> dict:
        return TutorAnswer(
            question=question, in_context=False, answer=REJECT_MESSAGE,
            key_points=[], source_pages=[], confidence="high",
        ).model_dump()

    def ask(self, question: str) -> dict:
        # Layer 1 rejection: retrieval check (cheap, no LLM call)
        results = self.store.similarity_search_with_relevance_scores(question, k=TOP_K)
        relevant = [doc for doc, score in results if score >= RELEVANCE_THRESHOLD]
        if not relevant:
            return self.rejection(question)

        # Build context, tagging every chunk with its page number (page numbers are 0-based)
        context = "\n\n".join(
            f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}" for doc in relevant
        )

        # Layer 2 rejection: the LLM itself decides in_context=false if chunks don't answer it
        result: TutorAnswer = self.chain.invoke({"context": context, "question": question})
        if not result.in_context:
            return self.rejection(question)
        return result.model_dump()


# ---------------- 5. CHAT LOOP ----------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python tutor_bot.py <path-to-pdf>")
        sys.exit(1)
    if not os.getenv("GOOGLE_API_KEY"):
        print("Please set the GOOGLE_API_KEY environment variable first.")
        sys.exit(1)

    tutor = PDFTutor(sys.argv[1])
    print("\nTutor ready! Ask questions about your PDF (type 'exit' to quit).\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print(json.dumps(tutor.ask(q), indent=2, ensure_ascii=False), "\n")


if __name__ == "__main__":
    main()
