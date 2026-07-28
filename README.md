# AI Search Engine (Multi-LLM Fallback)

A search engine that answers any query using web-grounded text results and images, with a multi-LLM fallback/verification chain: **Groq → Gemini (verifies/corrects) → Hugging Face (last resort)**.

## Features

- 🔍 Web text search (DuckDuckGo, no API key needed)
- 🖼️ Web image search (DuckDuckGo, no API key needed)
- 📄 Optional research paper search (arXiv, no API key needed)
- 🤖 Multi-LLM answer generation with fallback + verification
- 🖥️ Interactive frontend with a live model-relay indicator (see which LLM answered)

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API keys:
   ```bash
   cp .env.example .env
   ```
   - Groq key: https://console.groq.com/keys (free tier)
   - Gemini key: https://aistudio.google.com/app/apikey (free tier)
   - Hugging Face token: https://huggingface.co/settings/tokens (free)

3. Enable CORS in `main.py` so the frontend can call the API from the browser:
   ```python
   from fastapi.middleware.cors import CORSMiddleware

   app.add_middleware(
       CORSMiddleware,
       allow_origins=["*"],
       allow_methods=["*"],
       allow_headers=["*"],
   )
   ```

4. Run the server:
   ```bash
   uvicorn main:app --reload
   ```

5. Open http://127.0.0.1:8000/docs to test the `/search` endpoint interactively, or open `frontend_interactive.html` directly in your browser for the live search UI (it calls `http://127.0.0.1:8000/search` by default — edit the `API_BASE` constant near the top of the `<script>` tag if your server runs elsewhere).

## Example request

```json
POST /search
{
  "query": "How does a plant cell differ from an animal cell?",
  "include_images": true,
  "include_papers": false,
  "max_results": 5
}
```

## How the fallback works

1. **Groq** generates a fast draft answer, grounded only in the retrieved web text.
2. **Gemini** checks that draft against the same sources — if it's wrong or incomplete, Gemini replaces it with a corrected answer.
3. If Groq itself fails (rate limit, API error, etc.), **Hugging Face** Inference API is used instead so the user always gets an answer.

## Project Structure

```
ai-search-engine/
├── main.py                     # FastAPI app & /search endpoint
├── web_search.py                # DuckDuckGo + arXiv search logic
├── llm_clients.py                # Groq / Gemini / Hugging Face clients + fallback chain
├── frontend_v3_landing.html     # Static landing page
├── frontend_interactive.html    # Live search UI (calls /search directly)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Security Note

Never commit your real `.env` file or API keys. `.env` is already excluded via `.gitignore` — always double-check `git status` before committing, and rotate any key that gets exposed accidentally.

## Next steps you may want to add

- Caching (Redis) so repeated queries don't re-call the LLMs every time
- A vector DB (Qdrant/Chroma) if you want to build your own knowledge base over time
- Rate limiting per user if you deploy this publicly
- Streaming responses to the frontend (typing effect) instead of waiting for the full answer
