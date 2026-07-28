# AI Search Engine (Multi-LLM Fallback)

A search engine that answers any query using web-grounded text results and images,
with a multi-LLM fallback/verification chain: **Groq → Gemini (verifies/corrects) → Hugging Face (last resort)**.

## Features
- Web text search (DuckDuckGo, no API key needed)
- Web image search (DuckDuckGo, no API key needed)
- Optional research paper search (arXiv, no API key needed)
- Multi-LLM answer generation with fallback + verification

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API keys:
   ```
   cp .env.example .env
   ```
   - Groq key: https://console.groq.com/keys (free tier)
   - Gemini key: https://aistudio.google.com/app/apikey (free tier)
   - Hugging Face token: https://huggingface.co/settings/tokens (free)

3. Run the server:
   ```
   uvicorn main:app --reload
   ```

4. Open http://127.0.0.1:8000/docs to test the `/search` endpoint interactively.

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
2. **Gemini** checks that draft against the same sources — if it's wrong or
   incomplete, Gemini replaces it with a corrected answer.
3. If Groq itself fails (rate limit, API error, etc.), **Hugging Face**
   Inference API is used instead so the user always gets an answer.

## Next steps you may want to add
- A simple frontend (React/Next.js) to display the answer + image grid + paper cards
- Caching (Redis) so repeated queries don't re-call the LLMs every time
- A vector DB (Qdrant/Chroma) if you want to build your own knowledge base over time
- Rate limiting per user if you deploy this publicly
