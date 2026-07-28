"""
Web search module.

Fallback chain (in order):
1. Tavily      - built for LLM apps, free tier (1000 requests/month), no rate-limit issues
2. Serper.dev  - Google search results, free tier (2500 one-time credits)
3. DuckDuckGo  - free, no API key, but rate-limits aggressively (used as last resort)

If Tavily succeeds, Serper and DuckDuckGo are skipped entirely (saves API credits).
If Tavily fails or has no key set, Serper is tried next, then DuckDuckGo.
"""

import os
import time
import httpx
from dotenv import load_dotenv

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")


# ---------------------------------------------------------------------------
# Tavily
# ---------------------------------------------------------------------------

def _tavily_search(query: str, max_results: int, include_images: bool):
    if not TAVILY_API_KEY:
        return None  # no key set, skip
    try:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": query,
                "max_results": max_results,
                "include_images": include_images,
            },
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[Tavily failed] {e}")
        return None


# ---------------------------------------------------------------------------
# Serper.dev
# ---------------------------------------------------------------------------

def _serper_text(query: str, max_results: int):
    if not SERPER_API_KEY:
        return None
    try:
        resp = httpx.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[Serper text failed] {e}")
        return None


def _serper_images(query: str, max_results: int):
    if not SERPER_API_KEY:
        return None
    try:
        resp = httpx.post(
            "https://google.serper.dev/images",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[Serper images failed] {e}")
        return None


# ---------------------------------------------------------------------------
# DuckDuckGo (last resort - free but rate-limited)
# ---------------------------------------------------------------------------

def _ddg_with_retry(fn, retries: int = 2, base_delay: float = 2.0):
    from duckduckgo_search.exceptions import RatelimitException
    last_error = None
    for attempt in range(retries):
        try:
            return fn()
        except RatelimitException as e:
            last_error = e
            time.sleep(base_delay * (2 ** attempt))
        except Exception as e:
            last_error = e
            break
    print(f"[DuckDuckGo failed] {last_error}")
    return []


def _ddg_text(query: str, max_results: int):
    from duckduckgo_search import DDGS

    def _do():
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title"),
                    "snippet": r.get("body"),
                    "url": r.get("href"),
                })
        return results

    return _ddg_with_retry(_do)


def _ddg_images(query: str, max_results: int):
    from duckduckgo_search import DDGS

    def _do():
        results = []
        with DDGS() as ddgs:
            for r in ddgs.images(query, max_results=max_results):
                results.append({
                    "title": r.get("title"),
                    "image_url": r.get("image"),
                    "source_url": r.get("url"),
                    "thumbnail": r.get("thumbnail"),
                })
        return results

    return _ddg_with_retry(_do)


# ---------------------------------------------------------------------------
# Public functions used by main.py -- these run the fallback chain
# ---------------------------------------------------------------------------

def search_text(query: str, max_results: int = 5) -> list[dict]:
    """Fetch text search results. Tries Tavily -> Serper -> DuckDuckGo."""
    tavily_data = _tavily_search(query, max_results, include_images=False)
    if tavily_data and tavily_data.get("results"):
        return [
            {
                "title": r.get("title"),
                "snippet": r.get("content"),
                "url": r.get("url"),
            }
            for r in tavily_data["results"]
        ]

    serper_data = _serper_text(query, max_results)
    if serper_data and serper_data.get("organic"):
        return [
            {
                "title": r.get("title"),
                "snippet": r.get("snippet"),
                "url": r.get("link"),
            }
            for r in serper_data["organic"][:max_results]
        ]

    return _ddg_text(query, max_results)


def search_images(query: str, max_results: int = 5) -> list[dict]:
    """Fetch image search results. Tries Tavily -> Serper -> DuckDuckGo."""
    tavily_data = _tavily_search(query, max_results, include_images=True)
    if tavily_data and tavily_data.get("images"):
        return [
            {"title": query, "image_url": img, "source_url": "", "thumbnail": img}
            for img in tavily_data["images"][:max_results]
        ]

    serper_data = _serper_images(query, max_results)
    if serper_data and serper_data.get("images"):
        return [
            {
                "title": img.get("title"),
                "image_url": img.get("imageUrl"),
                "source_url": img.get("link"),
                "thumbnail": img.get("thumbnailUrl"),
            }
            for img in serper_data["images"][:max_results]
        ]

    return _ddg_images(query, max_results)


def search_papers(query: str, max_results: int = 5) -> list[dict]:
    """
    Fetch research paper results from arXiv (free, no key needed).
    Good for academic / research-style queries. Fails gracefully (returns
    an empty list) rather than crashing the whole /search request if arXiv
    is unreachable or returns something unexpected.
    """
    import xml.etree.ElementTree as ET

    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
    }
    try:
        resp = httpx.get(url, params=params, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        if not resp.text.strip():
            print("[arXiv failed] empty response body")
            return []
        root = ET.fromstring(resp.text)
    except Exception as e:
        print(f"[arXiv failed] {e}")
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}

    papers = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        id_el = entry.find("atom:id", ns)
        papers.append({
            "title": title_el.text.strip() if title_el is not None and title_el.text else "Untitled",
            "summary": summary_el.text.strip()[:400] if summary_el is not None and summary_el.text else "",
            "url": id_el.text.strip() if id_el is not None and id_el.text else "",
        })
    return papers
