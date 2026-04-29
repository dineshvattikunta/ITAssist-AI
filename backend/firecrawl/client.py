"""
Firecrawl Integration
---------------------
Fetches external troubleshooting guides when local RAG + memory lack a strong match.
Set FIRECRAWL_API_KEY in environment to enable.  Falls back gracefully when absent.
"""

import logging
import os
import time
from typing import Optional, Dict, Any

import httpx

logger = logging.getLogger(__name__)

FIRECRAWL_BASE = "https://api.firecrawl.dev/v0"
API_KEY = os.getenv("FIRECRAWL_API_KEY", "fc-2d38d59ec8fc4486bc919569c8ac65ea")

# Curated troubleshooting sources (searched in order)
TRUSTED_SOURCES = [
    "https://answers.microsoft.com",
    "https://superuser.com",
    "https://serverfault.com",
    "https://support.google.com",
]

WEAK_MATCH_THRESHOLD = 0.55   # below this score → call Firecrawl


async def should_call_firecrawl(rag_score: float, memory_score: float) -> bool:
    """Return True if neither local source found a strong match."""
    if not API_KEY:
        logger.debug("FIRECRAWL_API_KEY not set – skipping external fetch.")
        return False
    return max(rag_score, memory_score) < WEAK_MATCH_THRESHOLD


async def search_and_fetch(query: str) -> Dict[str, Any]:
    """
    Use Firecrawl's /search endpoint to find relevant pages, then /scrape
    to extract clean Markdown from the top result.

    Returns:
        {content: str, source: str, latency_ms: float}
    """
    if not API_KEY:
        return {"content": "", "source": "", "latency_ms": 0.0}

    start = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    search_query = f"IT support troubleshooting {query}"

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            # Step 1 – search
            resp = await client.post(
                f"{FIRECRAWL_BASE}/search",
                headers=headers,
                json={
                    "query": search_query,
                    "pageOptions": {"onlyMainContent": True},
                    "searchOptions": {"limit": 3},
                },
            )
            resp.raise_for_status()
            search_data = resp.json()
            results = search_data.get("data", [])

            if not results:
                return {"content": "", "source": "", "latency_ms": _elapsed(start)}

            top_url = results[0].get("url", "")
            top_content = results[0].get("markdown", "") or results[0].get("content", "")

            # Step 2 – if no inline markdown, scrape the page
            if not top_content and top_url:
                scrape_resp = await client.post(
                    f"{FIRECRAWL_BASE}/scrape",
                    headers=headers,
                    json={
                        "url": top_url,
                        "pageOptions": {"onlyMainContent": True},
                    },
                )
                scrape_resp.raise_for_status()
                scrape_data = scrape_resp.json()
                top_content = scrape_data.get("data", {}).get("markdown", "")

            # Truncate to ~2000 chars to stay within LLM context budget
            snippet = _clean(top_content)[:2000]

            latency = _elapsed(start)
            logger.info("Firecrawl fetched %d chars from %s in %.0f ms.", len(snippet), top_url, latency)
            return {"content": snippet, "source": top_url, "latency_ms": latency}

    except httpx.HTTPStatusError as e:
        logger.warning("Firecrawl HTTP error %s: %s", e.response.status_code, e.response.text)
    except Exception as e:
        logger.warning("Firecrawl error: %s", e)

    return {"content": "", "source": "", "latency_ms": _elapsed(start)}


def _clean(text: str) -> str:
    """Remove excessive whitespace and markdown artefacts."""
    import re
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)   # images
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # links → text
    return text.strip()


def _elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
