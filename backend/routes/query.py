"""
/query endpoint
---------------
Orchestrates RAG → Memory → (optional Firecrawl) → Ollama pipeline.
"""

import logging
import time
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from rag.store import retrieve as rag_retrieve
from memory.memento import retrieve_memory
from firecrawl.client import should_call_firecrawl, search_and_fetch
from ollama.llm import call_ollama

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryRequest(BaseModel):
    issue: str = Field(..., min_length=5, max_length=2000, description="User's IT issue description")
    use_firecrawl: Optional[bool] = Field(True, description="Allow Firecrawl fallback")
    top_k: Optional[int] = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    causes: list
    steps: list
    summary: str
    confidence: float
    sources: list
    rag_results: list
    memory_results: list
    firecrawl_used: bool
    firecrawl_source: str
    llm_latency_ms: float
    retrieval_latency_ms: float
    total_latency_ms: float
    model: str


@router.post("", response_model=QueryResponse)
async def query_issue(req: QueryRequest, request: Request):
    """
    Main troubleshooting pipeline:
    1. Retrieve from RAG vector store
    2. Retrieve from Memento memory
    3. (Optional) Fetch from Firecrawl if match is weak
    4. Build context and call Ollama
    5. Return structured response
    """
    total_start = time.perf_counter()
    m = request.app.state.metrics

    # ------------------------------------------------------------------ #
    # 1. RAG retrieval                                                     #
    # ------------------------------------------------------------------ #
    ret_start = time.perf_counter()
    rag_result = rag_retrieve(req.issue, top_k=req.top_k)
    rag_score = rag_result["score"]
    rag_results = rag_result["results"]
    if rag_results:
        m["rag_hits"] += 1
    logger.info("RAG: %d results, best score=%.3f", len(rag_results), rag_score)

    # ------------------------------------------------------------------ #
    # 2. Memory retrieval                                                  #
    # ------------------------------------------------------------------ #
    mem_result = retrieve_memory(req.issue, top_k=3)
    mem_score = mem_result["score"]
    mem_results = mem_result["results"]
    if mem_results:
        m["memory_hits"] += 1
    logger.info("Memory: %d results, best score=%.3f", len(mem_results), mem_score)

    retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000, 2)
    m["retrieval_latencies"].append(retrieval_latency_ms)

    # ------------------------------------------------------------------ #
    # 3. Firecrawl (optional)                                              #
    # ------------------------------------------------------------------ #
    firecrawl_content = ""
    firecrawl_source = ""
    firecrawl_used = False

    if req.use_firecrawl and await should_call_firecrawl(rag_score, mem_score):
        m["firecrawl_calls"] += 1
        fc = await search_and_fetch(req.issue)
        firecrawl_content = fc["content"]
        firecrawl_source = fc["source"]
        firecrawl_used = bool(firecrawl_content)
        logger.info("Firecrawl used: %s (%d chars)", firecrawl_source, len(firecrawl_content))

    # ------------------------------------------------------------------ #
    # 4. Build context for LLM                                            #
    # ------------------------------------------------------------------ #
    context_parts = []

    if mem_results:
        context_parts.append("=== Successful Past Fixes (Memory) ===")
        for mr in mem_results[:3]:
            context_parts.append(
                f"Issue: {mr['issue']}\nFix: {mr['solution']}\n"
                f"Success count: {mr.get('success_count', 0)}"
            )

    if rag_results:
        context_parts.append("\n=== Internal Knowledge Base ===")
        for rr in rag_results[:3]:
            context_parts.append(
                f"Title: {rr.get('title', '')}\n"
                f"Description: {rr.get('description', '')}\n"
                f"Solution: {rr.get('solution', '')}"
            )

    if firecrawl_content:
        context_parts.append(f"\n=== External Source: {firecrawl_source} ===")
        context_parts.append(firecrawl_content[:1500])

    context = "\n\n".join(context_parts) or "No context available."

    # ------------------------------------------------------------------ #
    # 5. LLM call                                                          #
    # ------------------------------------------------------------------ #
    m["llm_calls"] += 1
    llm_result = await call_ollama(req.issue, context)
    llm_latency_ms = llm_result.get("latency_ms", 0)
    m["llm_latencies"].append(llm_latency_ms)

    # Build sources list
    sources = []
    if mem_results:
        sources.append("Memento Memory")
    if rag_results:
        sources.append("Internal Logs (RAG)")
    if firecrawl_used:
        sources.append(f"Firecrawl: {firecrawl_source}")

    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

    return QueryResponse(
        causes=llm_result.get("causes", []),
        steps=llm_result.get("steps", []),
        summary=llm_result.get("summary", ""),
        confidence=llm_result.get("confidence", 0.0),
        sources=sources,
        rag_results=[
            {k: v for k, v in r.items() if k != "_score"} for r in rag_results[:3]
        ],
        memory_results=[
            {k: v for k, v in r.items() if k not in ("_score", "_similarity")}
            for r in mem_results
        ],
        firecrawl_used=firecrawl_used,
        firecrawl_source=firecrawl_source,
        llm_latency_ms=llm_latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=total_latency_ms,
        model=llm_result.get("model", "unknown"),
    )
