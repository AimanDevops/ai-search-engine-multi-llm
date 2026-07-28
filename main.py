"""
AI Search Engine - main entry point.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload

Then open: http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from web_search import search_text, search_images, search_papers
from llm_clients import get_answer

app = FastAPI(title="AI Search Engine")

# Allow a frontend (React/Next.js, etc.) running on a different origin to call this API.
# Tighten allow_origins to your actual frontend URL before deploying publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The search query, cannot be empty")
    include_images: bool = True
    include_papers: bool = False
    max_results: int = Field(default=5, ge=1, le=20, description="Number of results per source, 1-20")


@app.get("/")
def root():
    return {"status": "AI Search Engine is running"}


@app.post("/search")
def search(req: SearchRequest):
    import logging
    logger = logging.getLogger("uvicorn.error")

    # 1. Retrieve grounding text (always) — used by the LLM to answer accurately
    try:
        text_results = search_text(req.query, max_results=req.max_results)
    except Exception as e:
        logger.exception("search_text failed")
        raise HTTPException(status_code=502, detail=f"search_text failed: {e}")

    # 2. Retrieve images related to the query
    try:
        image_results = search_images(req.query, max_results=req.max_results) if req.include_images else []
    except Exception as e:
        logger.exception("search_images failed")
        raise HTTPException(status_code=502, detail=f"search_images failed: {e}")

    # 3. Retrieve research papers, if requested (e.g. academic queries)
    try:
        paper_results = search_papers(req.query, max_results=req.max_results) if req.include_papers else []
    except Exception as e:
        logger.exception("search_papers failed")
        raise HTTPException(status_code=502, detail=f"search_papers failed: {e}")

    # 4. Generate the answer via the multi-LLM fallback chain
    try:
        llm_result = get_answer(req.query, text_results + paper_results)
    except Exception as e:
        logger.exception("get_answer failed")
        raise HTTPException(status_code=502, detail=f"get_answer failed: {e}")

    return {
        "query": req.query,
        "answer": llm_result["answer"],
        "provider_chain": llm_result["provider_chain"],
        "text_sources": text_results,
        "images": image_results,
        "papers": paper_results,
    }
