"""
/health endpoint
----------------
Comprehensive health check for all system components.
"""

import logging

from fastapi import APIRouter
from ollama.llm import list_models
from rag.store import get_all_logs
from memory.memento import get_all_memory

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("")
async def health_check():
    """Return health status of all system components."""
    # Check Ollama
    try:
        models = await list_models()
        ollama_status = "ok" if models else "degraded"
        ollama_detail = f"{len(models)} model(s) available: {', '.join(models[:3])}"
    except Exception as e:
        ollama_status = "error"
        ollama_detail = str(e)

    # Check RAG
    try:
        logs = get_all_logs()
        rag_status = "ok" if logs else "empty"
        rag_detail = f"{len(logs)} log entries indexed"
    except Exception as e:
        rag_status = "error"
        rag_detail = str(e)

    # Check Memory
    try:
        entries = get_all_memory()
        mem_status = "ok"
        mem_detail = f"{len(entries)} memory entries"
    except Exception as e:
        mem_status = "error"
        mem_detail = str(e)

    all_ok = all(s in ("ok", "empty", "degraded") for s in [ollama_status, rag_status, mem_status])

    return {
        "status": "healthy" if all_ok else "degraded",
        "components": {
            "ollama": {"status": ollama_status, "detail": ollama_detail},
            "rag": {"status": rag_status, "detail": rag_detail},
            "memory": {"status": mem_status, "detail": mem_detail},
        },
    }
