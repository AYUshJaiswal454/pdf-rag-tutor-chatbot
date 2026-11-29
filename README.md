# PDF RAG Tutor Chatbot

A tutor chatbot that answers questions **only from a PDF** (RAG), replies in **JSON**, and **rejects out-of-context questions**.

Built with LangChain, Google Gemini (LLM + embeddings), FAISS, FastAPI and a Three.js web UI.

## How it works
1. The PDF is loaded with PyMuPDF and split into chunks.
2. Chunks are embedded with Gemini and stored in a FAISS vector index (saved to disk after the first run).
3. For each question, the top matching chunks are retrieved.
4. Gemini answers using only those chunks, returning structured JSON.

**Out-of-context rejection uses two checks:**
- *Retrieval check*: if no chunk's relevance score passes the threshold, the bot rejects without calling the LLM.
- *LLM check*: if the retrieved chunks don't actually contain the answer, the model sets `in_context: false`.

## JSON response format
```json
{
  "question": "Which planet is the hottest?",
  "in_context": true,
  "answer": "Venus is the hottest planet, not Mercury...",
  "key_points": ["Thick CO2 atmosphere traps heat"],
  "source_pages": [13],
  "confidence": "high"
}
```
Rejected questions return `"in_context": false` with the message *"Sorry, this question is outside the scope of the provided study material."*

## Files
| File | Purpose |
|------|---------|
| `tutor_bot.py` | RAG pipeline + terminal chat |
| `server.py` | FastAPI server with `POST /ask` (CORS enabled) |
| `index.html` | Chat website with a Three.js 3D background |
| `start_chatbot.command` | macOS one-click setup and launcher |
| `notes.pdf` | Source PDF (The Cosmos Field Guide) |

## Run it
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="your-gemini-key"

# Terminal chat
python tutor_bot.py notes.pdf

# Or the website
export PDF_PATH="notes.pdf"
uvicorn server:app --port 8000   # then open index.html
```
On macOS you can just double-click `start_chatbot.command`.
