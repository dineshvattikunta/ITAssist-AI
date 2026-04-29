"""
/logs endpoint
--------------
Read-only access to the internal knowledge base logs (used by RAG).
"""

import logging
from typing import Optional

from fastapi import APIRouter, Query

from rag.store import get_all_logs, retrieve as rag_retrieve

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("")
async def list_logs(
    search: Optional[str] = Query(None, description="Optional search query"),
    limit: int = Query(50, ge=1, le=200),
):
    """
    Return internal log entries.
    If *search* is provided, results are sorted by relevance via RAG.
    """
    if search:
        result = rag_retrieve(search, top_k=limit)
        entries = result["results"]
        return {
            "count": len(entries),
            "query": search,
            "entries": entries,
        }
    else:
        all_logs = get_all_logs()
        return {
            "count": len(all_logs),
            "query": None,
            "entries": all_logs[:limit],
        }


@router.get("/{log_id}")
async def get_log(log_id: str):
    """Return a single log entry by ID."""
    from fastapi import HTTPException
    logs = get_all_logs()
    for log in logs:
        if log.get("id") == log_id:
            return log
    raise HTTPException(status_code=404, detail=f"Log {log_id} not found.")
